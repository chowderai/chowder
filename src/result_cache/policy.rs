use super::*;

pub(super) fn get_u64(
    db: Database<Bytes, Bytes>,
    txn: &heed::RoTxn<'_>,
    key: &[u8],
) -> Result<Option<u64>, String> {
    let Some(bytes) = db.get(txn, key).map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let bytes: [u8; 8] = bytes
        .try_into()
        .map_err(|_| "invalid result-cache integer metadata".to_string())?;
    Ok(Some(u64::from_le_bytes(bytes)))
}

pub(super) fn put_u64(
    db: Database<Bytes, Bytes>,
    txn: &mut heed::RwTxn<'_>,
    key: &[u8],
    value: u64,
) -> Result<(), String> {
    let encoded = value.to_le_bytes();
    db.put(txn, key, encoded.as_slice())
        .map_err(|error| error.to_string())
}

pub(super) fn live_bytes_in_txn(
    handle: &CatalogHandle,
    txn: &heed::RoTxn<'_>,
) -> Result<u64, String> {
    Ok(accounting_in_txn(handle, txn)?.live_bytes)
}

pub(super) fn accounting_in_txn(
    handle: &CatalogHandle,
    txn: &heed::RoTxn<'_>,
) -> Result<CatalogCounters, String> {
    let Some(encoded) = handle
        .meta
        .get(txn, META_ACCOUNTING)
        .map_err(|error| error.to_string())?
    else {
        return Ok(CatalogCounters::default());
    };
    serde_json::from_slice(encoded).map_err(|error| error.to_string())
}

pub(super) fn put_accounting(
    meta: Database<Bytes, Bytes>,
    txn: &mut heed::RwTxn<'_>,
    counters: &CatalogCounters,
) -> Result<(), String> {
    let encoded = serde_json::to_vec(counters).map_err(|error| error.to_string())?;
    meta.put(txn, META_ACCOUNTING, &encoded)
        .map_err(|error| error.to_string())
}

pub(super) fn compute_accounting(
    entries: Database<Bytes, Bytes>,
    txn: &heed::RoTxn<'_>,
) -> Result<CatalogCounters, String> {
    let mut counters = CatalogCounters::default();
    for result in entries.iter(txn).map_err(|error| error.to_string())? {
        let (_, encoded) = result.map_err(|error| error.to_string())?;
        if let EntryVerdict::Compatible(entry) = decode_entry(encoded) {
            counters.add(&entry);
        }
    }
    Ok(counters)
}

pub(super) fn recompute_accounting(
    handle: &CatalogHandle,
    txn: &mut heed::RwTxn<'_>,
) -> Result<(), String> {
    let counters = compute_accounting(handle.entries, txn)?;
    put_accounting(handle.meta, txn, &counters)
}

pub(super) fn budget_in_txn(
    handle: &CatalogHandle,
    txn: &heed::RoTxn<'_>,
) -> Result<Option<u64>, String> {
    Ok(match get_u64(handle.meta, txn, META_BUDGET)? {
        Some(u64::MAX) | None => None,
        budget => budget,
    })
}
