//! Multi-Version Concurrency Control (MVCC) Snapshot-Isolation Store backed by
//! BTreeIndex + Checksummed Write-Ahead Log (WAL) with crash recovery!
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use crate::btree::BTreeIndex;
use crate::error::{DbError, DbResult};
use crate::wal::{WalLog, WalOp};

#[derive(Clone, Debug)]
struct VersionEntry {
    commit_ts: u64,
    txn_id: u64,
    value: Option<Vec<u8>>, // None = tombstone (deleted)
}

#[derive(Clone, Debug)]
struct ActiveTxn {
    txn_id: u64,
    read_ts: u64,
    write_set: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
}

pub struct MvccStore {
    wal: WalLog,
    versions: HashMap<Vec<u8>, Vec<VersionEntry>>,
    latest_index: BTreeIndex<Vec<u8>, Vec<u8>>,
    active_txns: HashMap<u64, ActiveTxn>,
    next_txn_id: u64,
    commit_clock: u64,
}

impl MvccStore {
    pub fn open(wal_path: &Path) -> DbResult<Self> {
        let mut wal = WalLog::open(wal_path)?;
        let rec = wal.recover_all(true)?;

        let mut store = MvccStore {
            wal,
            versions: HashMap::new(),
            latest_index: BTreeIndex::new(4),
            active_txns: HashMap::new(),
            next_txn_id: 1,
            commit_clock: 0,
        };

        // Replay WAL cleanly: ONLY committed transactions materialize into state!
        let mut pending: HashMap<u64, Vec<(Vec<u8>, Option<Vec<u8>>)>> = HashMap::new();
        let mut max_txn = 0u64;
        let mut max_ts = 0u64;

        for r in rec.records {
            match r.op {
                WalOp::Begin { txn_id } => {
                    max_txn = max_txn.max(txn_id);
                    pending.entry(txn_id).or_default();
                }
                WalOp::Put { txn_id, key, value } => {
                    max_txn = max_txn.max(txn_id);
                    pending.entry(txn_id).or_default().push((key, Some(value)));
                }
                WalOp::Delete { txn_id, key } => {
                    max_txn = max_txn.max(txn_id);
                    pending.entry(txn_id).or_default().push((key, None));
                }
                WalOp::Commit { txn_id, commit_ts } => {
                    max_txn = max_txn.max(txn_id);
                    max_ts = max_ts.max(commit_ts);
                    if let Some(ops) = pending.remove(&txn_id) {
                        for (k, v) in ops {
                            store.apply_committed_write(txn_id, commit_ts, k, v);
                        }
                    }
                }
                WalOp::Abort { txn_id } => {
                    max_txn = max_txn.max(txn_id);
                    pending.remove(&txn_id);
                }
                WalOp::Checkpoint { .. } => {}
            }
        }

        store.next_txn_id = max_txn + 1;
        store.commit_clock = max_ts;
        Ok(store)
    }

    fn apply_committed_write(&mut self, txn_id: u64, commit_ts: u64, key: Vec<u8>, val: Option<Vec<u8>>) {
        let hist = self.versions.entry(key.clone()).or_default();
        hist.push(VersionEntry {
            commit_ts,
            txn_id,
            value: val.clone(),
        });
        match val {
            Some(bytes) => {
                self.latest_index.insert(key, bytes);
            }
            None => {
                self.latest_index.remove(&key);
            }
        }
    }

    pub fn begin(&mut self) -> DbResult<u64> {
        let txn_id = self.next_txn_id;
        self.next_txn_id += 1;
        let read_ts = self.commit_clock;
        self.wal.append(WalOp::Begin { txn_id })?;
        self.active_txns.insert(
            txn_id,
            ActiveTxn {
                txn_id,
                read_ts,
                write_set: BTreeMap::new(),
            },
        );
        Ok(txn_id)
    }

    pub fn get(&self, txn_id: u64, key: &[u8]) -> DbResult<Option<Vec<u8>>> {
        let txn = self.active_txns.get(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        if let Some(local) = txn.write_set.get(key) {
            return Ok(local.clone());
        }
        Ok(self.read_at_ts(key, txn.read_ts))
    }

    pub fn get_latest(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.latest_index.get(&key.to_vec()).cloned()
    }

    pub fn scan_prefix(&self, txn_id: u64, prefix: &[u8]) -> DbResult<Vec<(Vec<u8>, Vec<u8>)>> {
        let txn = self.active_txns.get(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        let mut keys: HashSet<Vec<u8>> = HashSet::new();
        for k in self.versions.keys() {
            if k.starts_with(prefix) {
                keys.insert(k.clone());
            }
        }
        for k in txn.write_set.keys() {
            if k.starts_with(prefix) {
                keys.insert(k.clone());
            }
        }
        let mut sorted: Vec<Vec<u8>> = keys.into_iter().collect();
        sorted.sort();
        let mut out = Vec::new();
        for k in sorted {
            if let Some(v) = self.get(txn_id, &k)? {
                out.push((k, v));
            }
        }
        Ok(out)
    }

    pub fn put(&mut self, txn_id: u64, key: Vec<u8>, value: Vec<u8>) -> DbResult<()> {
        let txn = self.active_txns.get_mut(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        self.wal.append(WalOp::Put {
            txn_id,
            key: key.clone(),
            value: value.clone(),
        })?;
        txn.write_set.insert(key, Some(value));
        Ok(())
    }

    pub fn delete(&mut self, txn_id: u64, key: Vec<u8>) -> DbResult<()> {
        let txn = self.active_txns.get_mut(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        self.wal.append(WalOp::Delete {
            txn_id,
            key: key.clone(),
        })?;
        txn.write_set.insert(key, None);
        Ok(())
    }

    /// Snapshot-isolation commit with First-Committer-Wins write-write conflict detection!
    pub fn commit(&mut self, txn_id: u64) -> DbResult<u64> {
        let txn = self.active_txns.remove(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        for k in txn.write_set.keys() {
            if let Some(hist) = self.versions.get(k) {
                if let Some(last) = hist.last() {
                    if last.commit_ts > txn.read_ts && last.txn_id != txn.txn_id {
                        self.wal.append(WalOp::Abort { txn_id })?;
                        return Err(DbError::WriteConflict {
                            key: String::from_utf8_lossy(k).to_string(),
                            active_txn: txn_id,
                            conflict_txn: last.txn_id,
                        });
                    }
                }
            }
        }
        self.commit_clock += 1;
        let ts = self.commit_clock;
        self.wal.append(WalOp::Commit { txn_id, commit_ts: ts })?;
        self.wal.sync()?;
        for (k, v) in txn.write_set {
            self.apply_committed_write(txn_id, ts, k, v);
        }
        Ok(ts)
    }

    pub fn rollback(&mut self, txn_id: u64) -> DbResult<()> {
        self.active_txns.remove(&txn_id).ok_or(DbError::TxnNotActive(txn_id))?;
        self.wal.append(WalOp::Abort { txn_id })?;
        Ok(())
    }

    pub fn garbage_collect(&mut self) -> usize {
        let min_active = self
            .active_txns
            .values()
            .map(|t| t.read_ts)
            .min()
            .unwrap_or(self.commit_clock);
        let mut reclaimed = 0usize;
        for hist in self.versions.values_mut() {
            if hist.len() <= 1 {
                continue;
            }
            let keep_from = hist
                .iter()
                .rposition(|v| v.commit_ts <= min_active)
                .unwrap_or(0);
            if keep_from > 0 {
                hist.drain(0..keep_from);
                reclaimed += keep_from;
            }
        }
        reclaimed
    }

    pub fn verify_btree_invariants(&self) -> Result<usize, String> {
        self.latest_index.verify_invariants()
    }

    pub fn latest_len(&self) -> usize {
        self.latest_index.len()
    }

    pub fn commit_ts(&self) -> u64 {
        self.commit_clock
    }

    fn read_at_ts(&self, key: &[u8], read_ts: u64) -> Option<Vec<u8>> {
        let hist = self.versions.get(key)?;
        for entry in hist.iter().rev() {
            if entry.commit_ts <= read_ts {
                return entry.value.clone();
            }
        }
        None
    }
}
