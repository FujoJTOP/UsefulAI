//! Checksummed Write-Ahead Log (WAL) with atomic framing and crash recovery.
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{crc32_ieee, DbError, DbResult};

const WAL_MAGIC: [u8; 4] = *b"UQWL";
const WAL_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalOp {
    Begin { txn_id: u64 },
    Put { txn_id: u64, key: Vec<u8>, value: Vec<u8> },
    Delete { txn_id: u64, key: Vec<u8> },
    Commit { txn_id: u64, commit_ts: u64 },
    Abort { txn_id: u64 },
    Checkpoint { lsn: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalRecord {
    pub lsn: u64,
    pub op: WalOp,
}

impl WalRecord {
    pub fn encode(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(64);
        payload.extend_from_slice(&self.lsn.to_le_bytes());
        match &self.op {
            WalOp::Begin { txn_id } => {
                payload.push(1);
                payload.extend_from_slice(&txn_id.to_le_bytes());
            }
            WalOp::Put { txn_id, key, value } => {
                payload.push(2);
                payload.extend_from_slice(&txn_id.to_le_bytes());
                payload.extend_from_slice(&(key.len() as u32).to_le_bytes());
                payload.extend_from_slice(key);
                payload.extend_from_slice(&(value.len() as u32).to_le_bytes());
                payload.extend_from_slice(value);
            }
            WalOp::Delete { txn_id, key } => {
                payload.push(3);
                payload.extend_from_slice(&txn_id.to_le_bytes());
                payload.extend_from_slice(&(key.len() as u32).to_le_bytes());
                payload.extend_from_slice(key);
            }
            WalOp::Commit { txn_id, commit_ts } => {
                payload.push(4);
                payload.extend_from_slice(&txn_id.to_le_bytes());
                payload.extend_from_slice(&commit_ts.to_le_bytes());
            }
            WalOp::Abort { txn_id } => {
                payload.push(5);
                payload.extend_from_slice(&txn_id.to_le_bytes());
            }
            WalOp::Checkpoint { lsn } => {
                payload.push(6);
                payload.extend_from_slice(&lsn.to_le_bytes());
            }
        }
        let crc = crc32_ieee(&payload);
        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&crc.to_le_bytes());
        frame.extend_from_slice(&payload);
        frame
    }

    pub fn decode(payload: &[u8], base_offset: usize) -> DbResult<Self> {
        if payload.len() < 9 {
            return Err(DbError::CorruptWal {
                offset: base_offset,
                reason: "payload shorter than LSN + tag".to_string(),
            });
        }
        let mut lsn_b = [0u8; 8];
        lsn_b.copy_from_slice(&payload[0..8]);
        let lsn = u64::from_le_bytes(lsn_b);
        let tag = payload[8];
        let mut cur = 9usize;

        let read_u64 = |c: &mut usize| -> DbResult<u64> {
            if *c + 8 > payload.len() {
                return Err(DbError::CorruptWal { offset: base_offset + *c, reason: "truncated u64".into() });
            }
            let mut b = [0u8; 8];
            b.copy_from_slice(&payload[*c..*c + 8]);
            *c += 8;
            Ok(u64::from_le_bytes(b))
        };

        let read_vec = |c: &mut usize| -> DbResult<Vec<u8>> {
            if *c + 4 > payload.len() {
                return Err(DbError::CorruptWal { offset: base_offset + *c, reason: "truncated len".into() });
            }
            let mut b = [0u8; 4];
            b.copy_from_slice(&payload[*c..*c + 4]);
            *c += 4;
            let len = u32::from_le_bytes(b) as usize;
            if *c + len > payload.len() {
                return Err(DbError::CorruptWal { offset: base_offset + *c, reason: "truncated bytes".into() });
            }
            let v = payload[*c..*c + len].to_vec();
            *c += len;
            Ok(v)
        };

        let op = match tag {
            1 => WalOp::Begin { txn_id: read_u64(&mut cur)? },
            2 => {
                let txn_id = read_u64(&mut cur)?;
                let key = read_vec(&mut cur)?;
                let value = read_vec(&mut cur)?;
                WalOp::Put { txn_id, key, value }
            }
            3 => {
                let txn_id = read_u64(&mut cur)?;
                let key = read_vec(&mut cur)?;
                WalOp::Delete { txn_id, key }
            }
            4 => {
                let txn_id = read_u64(&mut cur)?;
                let commit_ts = read_u64(&mut cur)?;
                WalOp::Commit { txn_id, commit_ts }
            }
            5 => WalOp::Abort { txn_id: read_u64(&mut cur)? },
            6 => WalOp::Checkpoint { lsn: read_u64(&mut cur)? },
            t => {
                return Err(DbError::CorruptWal {
                    offset: base_offset + 8,
                    reason: format!("unknown WAL opcode {}", t),
                });
            }
        };
        Ok(WalRecord { lsn, op })
    }
}

pub struct WalLog {
    path: PathBuf,
    file: File,
    next_lsn: u64,
    bytes_written: u64,
}

#[derive(Clone, Debug)]
pub struct RecoveryOutcome {
    pub records: Vec<WalRecord>,
    pub valid_bytes: usize,
    pub truncated_tail_bytes: usize,
}

impl WalLog {
    pub fn open(path: &Path) -> DbResult<Self> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            file.write_all(&WAL_MAGIC)?;
            file.write_all(&WAL_VERSION.to_le_bytes())?;
            file.flush()?;
            return Ok(WalLog {
                path: path.to_path_buf(),
                file,
                next_lsn: 1,
                bytes_written: 8,
            });
        }

        let rec = Self::scan_file(&mut file, true)?;
        let last_lsn = rec.records.last().map(|r| r.lsn).unwrap_or(0);
        if rec.truncated_tail_bytes > 0 {
            file.set_len(rec.valid_bytes as u64)?;
        }
        file.seek(SeekFrom::End(0))?;
        Ok(WalLog {
            path: path.to_path_buf(),
            file,
            next_lsn: last_lsn + 1,
            bytes_written: rec.valid_bytes as u64,
        })
    }

    pub fn append(&mut self, op: WalOp) -> DbResult<u64> {
        let lsn = self.next_lsn;
        let rec = WalRecord { lsn, op };
        let frame = rec.encode();
        self.file.write_all(&frame)?;
        self.file.flush()?;
        self.next_lsn += 1;
        self.bytes_written += frame.len() as u64;
        Ok(lsn)
    }

    pub fn sync(&mut self) -> DbResult<()> {
        self.file.sync_data()?;
        Ok(())
    }

    pub fn current_lsn(&self) -> u64 {
        self.next_lsn.saturating_sub(1)
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Scan all committed/uncommitted records, tolerating a torn tail from simulated power loss!
    pub fn recover_all(&mut self, tolerate_torn_tail: bool) -> DbResult<RecoveryOutcome> {
        Self::scan_file(&mut self.file, tolerate_torn_tail)
    }

    fn scan_file(file: &mut File, tolerate_torn_tail: bool) -> DbResult<RecoveryOutcome> {
        file.seek(SeekFrom::Start(0))?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        if buf.len() < 8 || buf[0..4] != WAL_MAGIC {
            return Err(DbError::CorruptWal {
                offset: 0,
                reason: "invalid WAL magic header".to_string(),
            });
        }
        let mut ver_b = [0u8; 4];
        ver_b.copy_from_slice(&buf[4..8]);
        let ver = u32::from_le_bytes(ver_b);
        if ver != WAL_VERSION {
            return Err(DbError::CorruptWal {
                offset: 4,
                reason: format!("unsupported WAL version {}", ver),
            });
        }

        let mut offset = 8usize;
        let mut records = Vec::new();
        while offset < buf.len() {
            if offset + 8 > buf.len() {
                if tolerate_torn_tail {
                    break;
                }
                return Err(DbError::CorruptWal {
                    offset,
                    reason: "truncated record header".to_string(),
                });
            }
            let mut len_b = [0u8; 4];
            len_b.copy_from_slice(&buf[offset..offset + 4]);
            let plen = u32::from_le_bytes(len_b) as usize;
            let mut crc_b = [0u8; 4];
            crc_b.copy_from_slice(&buf[offset + 4..offset + 8]);
            let expected_crc = u32::from_le_bytes(crc_b);

            if offset + 8 + plen > buf.len() {
                if tolerate_torn_tail {
                    break;
                }
                return Err(DbError::CorruptWal {
                    offset,
                    reason: "truncated record payload".to_string(),
                });
            }
            let payload = &buf[offset + 8..offset + 8 + plen];
            let actual_crc = crc32_ieee(payload);
            if actual_crc != expected_crc {
                if tolerate_torn_tail {
                    break;
                }
                return Err(DbError::ChecksumMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
            let rec = WalRecord::decode(payload, offset + 8)?;
            records.push(rec);
            offset += 8 + plen;
        }
        let truncated_tail_bytes = buf.len().saturating_sub(offset);
        Ok(RecoveryOutcome {
            records,
            valid_bytes: offset,
            truncated_tail_bytes,
        })
    }
}
