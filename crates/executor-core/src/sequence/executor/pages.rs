//! Persistent radix table for lane-local, paired F32 cache allocations.

use super::{
    AllocationClass, DeltaCache, ExecutorError, InferenceOps, Rc, Result, Tensor, allocate, shape,
};

pub(crate) const PAGE_ROWS: u64 = 32;
const BITS: u32 = 4;
const FANOUT: usize = 1 << BITS;
pub(super) const SLAB_ROWS: u64 = PAGE_ROWS << BITS;

#[cfg(test)]
thread_local! {
    static COUNTS: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[cfg(test)]
pub(crate) fn counts() -> (usize, usize, usize) {
    COUNTS.get()
}

#[cfg(test)]
pub(super) fn copied() {
    let (nodes, copies, histories) = counts();
    COUNTS.set((nodes, copies + 1, histories));
}

#[cfg(test)]
pub(super) fn detached_history() {
    let (nodes, copies, histories) = counts();
    COUNTS.set((nodes, copies, histories + 1));
}

pub(super) struct Page<B: InferenceOps> {
    pub(super) key: Tensor<B>,
    pub(super) value: Tensor<B>,
}

enum Node<B: InferenceOps> {
    Branch([Option<Rc<Self>>; FANOUT]),
    Leaf([Option<Rc<Page<B>>>; FANOUT]),
    // A completed full-attention leaf is never written again.
    Slab(Rc<Page<B>>),
}

impl<B: InferenceOps> Clone for Node<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Branch(children) => Self::Branch(children.clone()),
            Self::Leaf(pages) => Self::Leaf(pages.clone()),
            Self::Slab(page) => Self::Slab(Rc::clone(page)),
        }
    }
}

impl<B: InferenceOps> Node<B> {
    fn empty(shift: u32) -> Self {
        if shift == 0 {
            Self::Leaf([const { None }; FANOUT])
        } else {
            Self::Branch([const { None }; FANOUT])
        }
    }

    fn slot(index: u64, shift: u32) -> usize {
        #[cfg(test)]
        {
            let (nodes, copies, histories) = counts();
            COUNTS.set((nodes + 1, copies, histories));
        }
        usize::from((index >> shift).to_le_bytes()[0]) & (FANOUT - 1)
    }

    fn leaf(&mut self, index: u64, shift: u32) -> &mut Self {
        let Self::Branch(children) = self else {
            return self;
        };
        let slot = Self::slot(index, shift);
        let child = children[slot].get_or_insert_with(|| Rc::new(Self::empty(shift - BITS)));
        Rc::make_mut(child).leaf(index, shift - BITS)
    }
}

pub(super) struct Pages<B: InferenceOps> {
    pub(super) capacity: u64,
    pub(super) width: u64,
    pub(super) end: u64,
    allocated: u64,
    shift: u32,
    root: Rc<Node<B>>,
    // A gather may still be queued when the last sibling disappears.
    displaced: Vec<Rc<Page<B>>>,
}

impl<B: InferenceOps> Pages<B> {
    pub(super) fn new(capacity: u64, width: u64) -> Self {
        let highest = capacity.saturating_sub(1) / PAGE_ROWS;
        let shift = highest.checked_ilog2().unwrap_or_default() / BITS * BITS;
        Self {
            capacity,
            width,
            end: 0,
            allocated: 0,
            shift,
            root: Rc::new(Node::empty(shift)),
            displaced: Vec::new(),
        }
    }

    pub(super) fn branch(&self) -> Self {
        Self {
            capacity: self.capacity,
            width: self.width,
            end: self.end,
            allocated: self.allocated,
            shift: self.shift,
            root: Rc::clone(&self.root),
            displaced: Vec::new(),
        }
    }

    pub(super) fn confirmed(&mut self) {
        self.displaced = Vec::new();
    }

    pub(super) fn valid(&self, capacity: u64, width: u64, end: u64, active: u64) -> bool {
        self.capacity == capacity
            && self.width == width
            && self.end == end
            && active <= capacity
            && self.displaced.is_empty()
            && (active.div_ceil(PAGE_ROWS)..=end.min(capacity).div_ceil(PAGE_ROWS))
                .contains(&self.allocated)
            && (active != 0 || self.allocated == 0)
    }

    #[cfg(test)]
    pub(super) fn root_id(&self) -> *const () {
        Rc::as_ptr(&self.root).cast()
    }

    pub(super) fn page(&self, index: u64) -> Option<&Rc<Page<B>>> {
        if index >= self.capacity.div_ceil(PAGE_ROWS) {
            return None;
        }
        let mut node = self.root.as_ref();
        let mut shift = self.shift;
        loop {
            let slot = Node::<B>::slot(index, shift);
            match node {
                Node::Leaf(pages) => return pages[slot].as_ref(),
                Node::Slab(page) => return Some(page),
                Node::Branch(children) => {
                    node = children[slot].as_deref()?;
                    shift -= BITS;
                }
            }
        }
    }

    // Only seal complete, aligned leaves belonging to the current prefill.
    // Earlier quanta may still be gather sources until this submission fences.
    pub(super) fn seal(&mut self, backend: &mut B, row: u64) -> Result<&mut Page<B>> {
        if !row.is_multiple_of(SLAB_ROWS) || self.capacity.saturating_sub(row) < SLAB_ROWS {
            return Err(ExecutorError::OutOfBounds("invalid cache slab extent"));
        }
        let leaf = Rc::make_mut(&mut self.root).leaf(row / PAGE_ROWS, self.shift);
        let Node::Leaf(entries) = leaf else {
            return Err(ExecutorError::InvalidArgument("cache slab already sealed"));
        };
        let extent = shape(SLAB_ROWS, self.width)?;
        let slab = Page {
            key: allocate(backend, extent, AllocationClass::Cache)?,
            value: allocate(backend, extent, AllocationClass::Cache)?,
        };
        let occupied = entries.iter().flatten().count();
        if occupied != 0 {
            self.displaced
                .try_reserve(occupied)
                .map_err(|_| ExecutorError::ResourceLimit("cache retention allocation failed"))?;
            self.displaced
                .extend(entries.iter_mut().filter_map(Option::take));
        }
        self.allocated += (FANOUT - occupied) as u64;
        *leaf = Node::Slab(Rc::new(slab));
        let Node::Slab(page) = leaf else {
            unreachable!()
        };
        Rc::get_mut(page).ok_or(ExecutorError::BackendFailure("cache slab is not private"))
    }

    // Detach the complete path before looking at the leaf reference count.
    // Return the displaced source for copying any rows that remain visible.
    pub(super) fn writable(
        &mut self,
        backend: &mut B,
        index: u64,
    ) -> Result<(&mut Page<B>, Option<&Page<B>>)> {
        if index >= self.capacity.div_ceil(PAGE_ROWS) {
            return Err(ExecutorError::OutOfBounds("cache page outside capacity"));
        }
        let rows = PAGE_ROWS.min(self.capacity - index * PAGE_ROWS);
        let Node::Leaf(entries) = Rc::make_mut(&mut self.root).leaf(index, self.shift) else {
            return Err(ExecutorError::InvalidArgument(
                "cannot overwrite cache slab",
            ));
        };
        let entry = &mut entries[Node::<B>::slot(index, 0)];
        let mut source = None;
        // Weak observers alone do not require a new device allocation.
        if entry.as_ref().is_some_and(|page| Rc::weak_count(page) != 0)
            && let Some(page) = entry.take()
        {
            *entry = Some(match Rc::try_unwrap(page) {
                Ok(private) => Rc::new(private),
                Err(shared) => shared,
            });
        }
        if entry.as_mut().and_then(Rc::get_mut).is_none() {
            let extent = shape(rows, self.width)?;
            let next = Rc::new(Page {
                key: allocate(backend, extent, AllocationClass::Cache)?,
                value: allocate(backend, extent, AllocationClass::Cache)?,
            });
            if entry.is_some() {
                self.displaced.try_reserve(1).map_err(|_| {
                    ExecutorError::ResourceLimit("cache retention allocation failed")
                })?;
            }
            if let Some(previous) = entry.replace(next) {
                self.displaced.push(previous);
                source = self.displaced.last().map(Rc::as_ref);
            } else {
                self.allocated += 1;
            }
        }
        let page = entry
            .as_mut()
            .and_then(Rc::get_mut)
            .ok_or(ExecutorError::BackendFailure("cache page is not private"))?;
        Ok((page, source))
    }

    pub(super) fn retire(self, shared: &mut Retained<B>, buffers: &mut Vec<B::Buffer>) {
        shared.retire_node(self.root, buffers);
        for page in self.displaced {
            shared.retire_page(page, buffers);
        }
    }
}

// A uniquely owned publication can still share descendants with other roots.
// Stop at such nodes: the retirement queue cannot own cloned raw handles.
pub(super) struct Retained<B: InferenceOps> {
    nodes: Vec<Rc<Node<B>>>,
    pages: Vec<Rc<Page<B>>>,
    tensors: Vec<Rc<Tensor<B>>>,
    deltas: Vec<Rc<DeltaCache<B>>>,
}

impl<B: InferenceOps> Default for Retained<B> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            pages: Vec::new(),
            tensors: Vec::new(),
            deltas: Vec::new(),
        }
    }
}

impl<B: InferenceOps> Retained<B> {
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
            && self.pages.is_empty()
            && self.tensors.is_empty()
            && self.deltas.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.pages.clear();
        self.tensors.clear();
        self.deltas.clear();
    }

    pub(super) fn retire_tensor(&mut self, tensor: Rc<Tensor<B>>, buffers: &mut Vec<B::Buffer>) {
        match Rc::try_unwrap(tensor) {
            Ok(tensor) => buffers.push(tensor.buffer),
            Err(shared) => self.tensors.push(shared),
        }
    }

    pub(super) fn retire_delta(&mut self, delta: Rc<DeltaCache<B>>, buffers: &mut Vec<B::Buffer>) {
        match Rc::try_unwrap(delta) {
            Ok(delta) => buffers.extend([delta.history.buffer, delta.matrix.buffer]),
            Err(shared) => self.deltas.push(shared),
        }
    }

    fn retire_page(&mut self, page: Rc<Page<B>>, buffers: &mut Vec<B::Buffer>) {
        match Rc::try_unwrap(page) {
            Ok(page) => buffers.extend([page.key.buffer, page.value.buffer]),
            Err(shared) => self.pages.push(shared),
        }
    }

    fn retire_node(&mut self, node: Rc<Node<B>>, buffers: &mut Vec<B::Buffer>) {
        match Rc::try_unwrap(node) {
            Err(shared) => self.nodes.push(shared),
            Ok(Node::Branch(children)) => {
                for child in children.into_iter().flatten() {
                    self.retire_node(child, buffers);
                }
            }
            Ok(Node::Slab(page)) => self.retire_page(page, buffers),
            Ok(Node::Leaf(pages)) => {
                for page in pages.into_iter().flatten() {
                    self.retire_page(page, buffers);
                }
            }
        }
    }
}
