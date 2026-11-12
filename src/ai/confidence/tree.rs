use indexmap::IndexMap;
use serde::Serialize;

/// A probability for every value, in the shape of the document itself.
///
/// The Python original expresses this as a recursive type alias
/// (`float | list[Confidence] | dict[str, Confidence]`). Rust needs a real enum,
/// which costs a `match` at the use site but makes the three cases exhaustive.
///
/// `Serialize` is derived and untagged, so a twin round-trips to JSON that looks
/// exactly like the document it mirrors -- which is what makes it printable
/// alongside the model's own output.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Confidence {
    Score(f64),
    Array(Vec<Confidence>),
    /// `IndexMap` rather than `BTreeMap`: the twin mirrors the document, so keys
    /// stay in the order the model emitted them.
    ///
    /// A repeated key also resolves correctly here for free. `IndexMap::insert`
    /// overwrites the value but keeps the original position, which is exactly
    /// what `json.loads` does -- last value wins, at the first occurrence's
    /// position. The Python implementation needs its placements filled in
    /// reverse to achieve the same thing.
    Object(IndexMap<String, Confidence>),
}

#[cfg(test)]
impl Confidence {
    /// The lowest score anywhere in the subtree.
    ///
    /// Containers deliberately hold no score of their own, so this is how a
    /// caller asks "how confident was the model about this object as a whole".
    /// Returns `None` only for a container with no scalars beneath it.
    pub fn min(&self) -> Option<f64> {
        match self {
            Confidence::Score(value) => Some(*value),
            Confidence::Array(items) => items.iter().filter_map(Confidence::min).reduce(f64::min),
            Confidence::Object(fields) => {
                fields.values().filter_map(Confidence::min).reduce(f64::min)
            }
        }
    }

    /// Every score in the tree, paired with the path of keys and indices that
    /// reaches it. Mirrors the `flatten_confidence` test helper.
    pub fn flatten(&self) -> Vec<(Vec<PathSegment>, f64)> {
        let mut found = Vec::new();
        self.flatten_into(&mut Vec::new(), &mut found);
        found
    }

    fn flatten_into(&self, path: &mut Vec<PathSegment>, found: &mut Vec<(Vec<PathSegment>, f64)>) {
        match self {
            Confidence::Score(value) => found.push((path.clone(), *value)),
            Confidence::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    path.push(PathSegment::Index(index));
                    item.flatten_into(path, found);
                    path.pop();
                }
            }
            Confidence::Object(fields) => {
                for (key, value) in fields {
                    path.push(PathSegment::Key(key.clone()));
                    value.flatten_into(path, found);
                    path.pop();
                }
            }
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PathSegment {
    Key(String),
    Index(usize),
}

#[cfg(test)]
impl std::fmt::Display for PathSegment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PathSegment::Key(key) => write!(f, "{key}"),
            PathSegment::Index(index) => write!(f, "{index}"),
        }
    }
}
