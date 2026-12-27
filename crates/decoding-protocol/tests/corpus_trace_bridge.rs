use serde_json::Value;

fn semantic_value(left: &Value, right: &Value) -> Result<bool, String> {
    match (left, right) {
        (Value::Null, Value::Null) => Ok(true),
        (Value::Bool(left), Value::Bool(right)) => Ok(left == right),
        (Value::Number(left), Value::Number(right)) => {
            let left = left
                .as_f64()
                .ok_or_else(|| format!("non-binary64 left number {left}"))?;
            let right = right
                .as_f64()
                .ok_or_else(|| format!("non-binary64 right number {right}"))?;
            if !left.is_finite() || !right.is_finite() {
                return Err("non-finite semantic comparison".into());
            }
            // Compare exact binary64 values, treating signed zeros as equal.
            Ok(left.partial_cmp(&right) == Some(std::cmp::Ordering::Equal))
        }
        (Value::String(left), Value::String(right)) => Ok(left == right),
        (Value::Array(left), Value::Array(right)) => {
            if left.len() != right.len() {
                return Ok(false);
            }
            for (left, right) in left.iter().zip(right) {
                if !semantic_value(left, right)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::Object(left), Value::Object(right)) => {
            if left.len() != right.len() {
                return Ok(false);
            }
            for (key, value) in left {
                let Some(other) = right.get(key) else {
                    return Ok(false);
                };
                if !semantic_value(value, other)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[test]
fn bridge_semantic_value_controls_binary64_without_type_coercion()
-> Result<(), Box<dyn std::error::Error>> {
    let one: Value = serde_json::from_str("1")?;
    let one_point_zero: Value = serde_json::from_str("1.0")?;
    let boolean: Value = serde_json::from_str("true")?;
    let changed: Value = serde_json::from_str("2")?;
    let first: Value = serde_json::from_str("[1,2]")?;
    let reversed: Value = serde_json::from_str("[2,1]")?;
    assert!(semantic_value(&one, &one_point_zero)?);
    assert!(!semantic_value(&one, &boolean)?);
    assert!(!semantic_value(&one, &changed)?);
    assert!(!semantic_value(&first, &reversed)?);
    Ok(())
}
