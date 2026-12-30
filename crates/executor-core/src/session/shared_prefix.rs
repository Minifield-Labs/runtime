//! Lane-local publication directory. No key or device page is owned by the index.
use super::{
    Graph,
    checkpoint::HiddenRow,
    state::{RootOutput, RootPrefix, State},
};
use crate::{SequenceExecutor, SequencePrefix};
use minifield_engine_api::{EncoderOps, ExecutorError, Result};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::Arc,
};

const FULL: ExecutorError = ExecutorError::ResourceLimit("prefix directory exhausted");

pub(super) struct Domains<B: EncoderOps>(RefCell<Vec<Weak<Domain<B>>>>);

impl<B: EncoderOps> Domains<B> {
    pub fn new() -> Self {
        Self(RefCell::default())
    }

    pub fn acquire(&self, graph: &Rc<Graph<B>>, limit: u64) -> Result<Rc<Domain<B>>> {
        let mut domains = self.0.borrow_mut();
        domains.retain(|entry| entry.strong_count() != 0);
        if let Some(existing) = domains
            .iter()
            .filter_map(Weak::upgrade)
            .find(|d| d.limit == limit)
        {
            return Ok(existing);
        }
        domains.try_reserve(1).map_err(|_| FULL)?;
        let domain = Rc::new(Domain {
            graph: graph.session_view(limit)?,
            limit,
            records: RefCell::default(),
        });
        domains.push(Rc::downgrade(&domain));
        Ok(domain)
    }
}

// One immutable graph fixes generation, numerical policy, output selection and
// capacity. A whole request fixes every quantum and the final output boundary.
pub(super) struct Domain<B: EncoderOps> {
    pub graph: Rc<Graph<B>>,
    limit: u64,
    records: RefCell<Vec<Weak<Record<B>>>>,
}

pub(super) struct Record<B: EncoderOps> {
    // Only the identity survives: a continuation never pins a previous window.
    base: Weak<Self>,
    epoch: Rc<()>,
    ids: Vec<u32>,
    prefix: Option<SequencePrefix<B>>,
    hidden: HiddenRow,
    scores: Arc<Vec<f32>>,
    position: u64,
}

impl<B: EncoderOps> Record<B> {
    pub fn matches_policy(&self, epoch: &Rc<()>) -> bool {
        Rc::ptr_eq(&self.epoch, epoch)
    }

    pub fn install(
        self: &Rc<Self>,
        state: &mut State<B>,
        root: &SequenceExecutor<B>,
    ) -> Result<()> {
        let prefix = self
            .prefix
            .as_ref()
            .map(|p| root.restore_state(p))
            .transpose()?;
        let payload = Arc::make_mut(&mut state.payload);
        payload.hidden.clone_from(&self.hidden);
        payload.scores.clone_from(&self.scores);
        state.prefix = prefix.map(RootPrefix::Single);
        state.position = self.position;
        state.token_eos = false;
        state.frame_eos = false;
        state.record = Some(Rc::clone(self));
        Ok(())
    }
}

impl<B: EncoderOps> Domain<B> {
    pub fn lookup(&self, state: &State<B>, ids: &[u32], epoch: &Rc<()>) -> Option<Rc<Record<B>>> {
        let base = state.record.as_ref().map(Rc::downgrade).unwrap_or_default();
        let mut records = self.records.borrow_mut();
        records.retain(|entry| entry.strong_count() != 0);
        records
            .iter()
            .filter_map(Weak::upgrade)
            .find(|r| r.matches_policy(epoch) && r.base.ptr_eq(&base) && r.ids == ids)
    }

    pub fn publish(
        &self,
        state: &mut State<B>,
        root: &SequenceExecutor<B>,
        ids: Vec<u32>,
        position: u64,
        result: RootOutput<B>,
    ) -> Result<()> {
        // Another slot may have completed the same request between polls.
        let epoch = root.policy_epoch();
        if let Some(record) = self.lookup(state, &ids, &epoch) {
            return record.install(state, root);
        }
        let mut records = self.records.borrow_mut();
        records.try_reserve(1).map_err(|_| FULL)?;
        let base = state.record.as_ref().map(Rc::downgrade).unwrap_or_default();
        let prefix = result
            .prefix
            .as_ref()
            .map(RootPrefix::single)
            .transpose()?
            .cloned();
        state.set_root(result, root.config().hidden_size as usize);
        state.position = position;
        let record = Rc::new(Record {
            base,
            epoch,
            ids,
            position,
            prefix,
            hidden: state.payload.hidden.clone(),
            scores: Arc::clone(&state.payload.scores),
        });
        records.push(Rc::downgrade(&record));
        state.record = Some(record);
        Ok(())
    }
}
