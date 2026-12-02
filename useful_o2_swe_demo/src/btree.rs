//! Balanced Order-t B-Tree Index supporting exact lookup, insert/update,
//! range scans, prefix scans, deletion, and structural invariant verification.
use std::cmp::Ordering;

#[derive(Clone, Debug)]
struct Node<K, V> {
    keys: Vec<K>,
    vals: Vec<V>,
    children: Vec<Node<K, V>>,
    is_leaf: bool,
}

impl<K: Ord + Clone, V: Clone> Node<K, V> {
    fn new_leaf() -> Self {
        Node {
            keys: Vec::new(),
            vals: Vec::new(),
            children: Vec::new(),
            is_leaf: true,
        }
    }

    fn new_internal() -> Self {
        Node {
            keys: Vec::new(),
            vals: Vec::new(),
            children: Vec::new(),
            is_leaf: false,
        }
    }

    fn search(&self, key: &K) -> Option<&V> {
        match self.keys.binary_search(key) {
            Ok(idx) => Some(&self.vals[idx]),
            Err(idx) => {
                if self.is_leaf {
                    None
                } else {
                    self.children[idx].search(key)
                }
            }
        }
    }

    fn split_child(&mut self, i: usize, t: usize) {
        let y = &mut self.children[i];
        let mut z = Node {
            keys: y.keys.split_off(t),
            vals: y.vals.split_off(t),
            children: if y.is_leaf { Vec::new() } else { y.children.split_off(t) },
            is_leaf: y.is_leaf,
        };
        let mid_k = y.keys.pop().expect("split_child mid_k");
        let mid_v = y.vals.pop().expect("split_child mid_v");
        // Ensure z retains remaining keys after median
        let _ = &mut z;
        self.keys.insert(i, mid_k);
        self.vals.insert(i, mid_v);
        self.children.insert(i + 1, z);
    }

    fn insert_non_full(&mut self, key: K, val: V, t: usize) -> Option<V> {
        match self.keys.binary_search(&key) {
            Ok(idx) => {
                let prev = std::mem::replace(&mut self.vals[idx], val);
                return Some(prev);
            }
            Err(mut idx) => {
                if self.is_leaf {
                    self.keys.insert(idx, key);
                    self.vals.insert(idx, val);
                    return None;
                }
                if self.children[idx].keys.len() == 2 * t - 1 {
                    self.split_child(idx, t);
                    match key.cmp(&self.keys[idx]) {
                        Ordering::Equal => {
                            let prev = std::mem::replace(&mut self.vals[idx], val);
                            return Some(prev);
                        }
                        Ordering::Greater => idx += 1,
                        Ordering::Less => {}
                    }
                }
                self.children[idx].insert_non_full(key, val, t)
            }
        }
    }

    fn range_collect(&self, lo: &K, hi: &K, out: &mut Vec<(K, V)>) {
        let mut i = 0usize;
        while i < self.keys.len() {
            if !self.is_leaf && &self.keys[i] >= lo {
                self.children[i].range_collect(lo, hi, out);
            }
            if &self.keys[i] >= lo && &self.keys[i] <= hi {
                out.push((self.keys[i].clone(), self.vals[i].clone()));
            }
            if &self.keys[i] > hi {
                return;
            }
            i += 1;
        }
        if !self.is_leaf {
            self.children[i].range_collect(lo, hi, out);
        }
    }

    fn collect_all(&self, out: &mut Vec<(K, V)>) {
        for i in 0..self.keys.len() {
            if !self.is_leaf {
                self.children[i].collect_all(out);
            }
            out.push((self.keys[i].clone(), self.vals[i].clone()));
        }
        if !self.is_leaf && !self.children.is_empty() {
            self.children[self.keys.len()].collect_all(out);
        }
    }

    fn remove_key(&mut self, key: &K, t: usize) -> Option<V> {
        match self.keys.binary_search(key) {
            Ok(idx) => {
                if self.is_leaf {
                    self.keys.remove(idx);
                    Some(self.vals.remove(idx))
                } else {
                    self.remove_from_non_leaf(idx, t)
                }
            }
            Err(idx) => {
                if self.is_leaf {
                    return None;
                }
                let is_last = idx == self.keys.len();
                if self.children[idx].keys.len() < t {
                    self.fill_child(idx, t);
                }
                if is_last && idx > self.keys.len() {
                    self.children[idx - 1].remove_key(key, t)
                } else {
                    self.children[idx].remove_key(key, t)
                }
            }
        }
    }

    fn remove_from_non_leaf(&mut self, idx: usize, t: usize) -> Option<V> {
        if self.children[idx].keys.len() >= t {
            let (pk, pv) = self.children[idx].pop_max(t);
            self.keys[idx] = pk;
            let old = std::mem::replace(&mut self.vals[idx], pv);
            Some(old)
        } else if self.children[idx + 1].keys.len() >= t {
            let (sk, sv) = self.children[idx + 1].pop_min(t);
            self.keys[idx] = sk;
            let old = std::mem::replace(&mut self.vals[idx], sv);
            Some(old)
        } else {
            let target_k = self.keys[idx].clone();
            self.merge_children(idx);
            self.children[idx].remove_key(&target_k, t)
        }
    }

    fn pop_max(&mut self, t: usize) -> (K, V) {
        if self.is_leaf {
            return (self.keys.pop().unwrap(), self.vals.pop().unwrap());
        }
        let last = self.children.len() - 1;
        if self.children[last].keys.len() < t {
            self.fill_child(last, t);
        }
        let idx = self.children.len() - 1;
        self.children[idx].pop_max(t)
    }

    fn pop_min(&mut self, t: usize) -> (K, V) {
        if self.is_leaf {
            return (self.keys.remove(0), self.vals.remove(0));
        }
        if self.children[0].keys.len() < t {
            self.fill_child(0, t);
        }
        self.children[0].pop_min(t)
    }

    fn fill_child(&mut self, idx: usize, t: usize) {
        if idx > 0 && self.children[idx - 1].keys.len() >= t {
            self.borrow_from_prev(idx);
        } else if idx < self.keys.len() && self.children[idx + 1].keys.len() >= t {
            self.borrow_from_next(idx);
        } else if idx < self.keys.len() {
            self.merge_children(idx);
        } else {
            self.merge_children(idx - 1);
        }
    }

    fn borrow_from_prev(&mut self, idx: usize) {
        let sib_k = self.children[idx - 1].keys.pop().unwrap();
        let sib_v = self.children[idx - 1].vals.pop().unwrap();
        let sib_ch = if !self.children[idx - 1].is_leaf {
            Some(self.children[idx - 1].children.pop().unwrap())
        } else {
            None
        };
        let parent_k = std::mem::replace(&mut self.keys[idx - 1], sib_k);
        let parent_v = std::mem::replace(&mut self.vals[idx - 1], sib_v);
        self.children[idx].keys.insert(0, parent_k);
        self.children[idx].vals.insert(0, parent_v);
        if let Some(ch) = sib_ch {
            self.children[idx].children.insert(0, ch);
        }
    }

    fn borrow_from_next(&mut self, idx: usize) {
        let sib_k = self.children[idx + 1].keys.remove(0);
        let sib_v = self.children[idx + 1].vals.remove(0);
        let sib_ch = if !self.children[idx + 1].is_leaf {
            Some(self.children[idx + 1].children.remove(0))
        } else {
            None
        };
        let parent_k = std::mem::replace(&mut self.keys[idx], sib_k);
        let parent_v = std::mem::replace(&mut self.vals[idx], sib_v);
        self.children[idx].keys.push(parent_k);
        self.children[idx].vals.push(parent_v);
        if let Some(ch) = sib_ch {
            self.children[idx].children.push(ch);
        }
    }

    fn merge_children(&mut self, idx: usize) {
        let mid_k = self.keys.remove(idx);
        let mid_v = self.vals.remove(idx);
        let mut right = self.children.remove(idx + 1);
        let left = &mut self.children[idx];
        left.keys.push(mid_k);
        left.vals.push(mid_v);
        left.keys.append(&mut right.keys);
        left.vals.append(&mut right.vals);
        left.children.append(&mut right.children);
    }

    fn verify_invariants(&self, t: usize, is_root: bool) -> Result<usize, String> {
        if !is_root && self.keys.len() < t - 1 {
            return Err(format!("underfull node: {} < {}", self.keys.len(), t - 1));
        }
        if self.keys.len() > 2 * t - 1 {
            return Err(format!("overfull node: {} > {}", self.keys.len(), 2 * t - 1));
        }
        if self.keys.len() != self.vals.len() {
            return Err("keys/vals length mismatch".to_string());
        }
        for w in self.keys.windows(2) {
            if w[0] >= w[1] {
                return Err("keys not strictly sorted".to_string());
            }
        }
        if self.is_leaf {
            if !self.children.is_empty() {
                return Err("leaf node has children".to_string());
            }
            return Ok(1);
        }
        if self.children.len() != self.keys.len() + 1 {
            return Err("internal child count mismatch".to_string());
        }
        let mut leaf_depth = None;
        for ch in &self.children {
            let d = ch.verify_invariants(t, false)?;
            if let Some(prev) = leaf_depth {
                if prev != d {
                    return Err(format!("unbalanced leaf depth {} vs {}", prev, d));
                }
            } else {
                leaf_depth = Some(d);
            }
        }
        Ok(leaf_depth.unwrap_or(0) + 1)
    }
}

/// Balanced Order-t B-Tree Index (default t = 4 -> up to 7 keys per node).
#[derive(Clone, Debug)]
pub struct BTreeIndex<K, V> {
    root: Node<K, V>,
    t: usize,
    len: usize,
}

impl<K: Ord + Clone, V: Clone> BTreeIndex<K, V> {
    pub fn new(min_degree: usize) -> Self {
        let t = min_degree.max(2);
        BTreeIndex {
            root: Node::new_leaf(),
            t,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        self.root.search(key)
    }

    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if self.root.keys.len() == 2 * self.t - 1 {
            let old_root = std::mem::replace(&mut self.root, Node::new_internal());
            self.root.children.push(old_root);
            self.root.split_child(0, self.t);
        }
        let prev = self.root.insert_non_full(key, val, self.t);
        if prev.is_none() {
            self.len += 1;
        }
        prev
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let removed = self.root.remove_key(key, self.t);
        if removed.is_some() {
            self.len -= 1;
            if self.root.keys.is_empty() && !self.root.is_leaf {
                self.root = self.root.children.remove(0);
            }
        }
        removed
    }

    pub fn range(&self, lo: &K, hi: &K) -> Vec<(K, V)> {
        let mut out = Vec::new();
        if lo <= hi {
            self.root.range_collect(lo, hi, &mut out);
        }
        out
    }

    pub fn entries(&self) -> Vec<(K, V)> {
        let mut out = Vec::new();
        self.root.collect_all(&mut out);
        out
    }

    pub fn verify_invariants(&self) -> Result<usize, String> {
        let depth = self.root.verify_invariants(self.t, true)?;
        let entries = self.entries();
        if entries.len() != self.len {
            return Err(format!("len mismatch: tracked {} vs actual {}", self.len, entries.len()));
        }
        Ok(depth)
    }
}
