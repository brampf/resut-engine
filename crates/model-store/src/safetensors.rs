//! Bounded Safetensors ingestion for the two pinned checkpoint dtypes.
//! Payloads stay in their original little-endian representation.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Write},
};

use resut_contracts::{DType, Sha256, json::decode_object};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256 as Hasher};

use crate::{
    Failure, Result,
    catalog::Asset,
    files::{Deadline, asset_error},
};

const HEADER_LIMIT: u64 = 1024 * 1024;
const BUFFER_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
enum StoredDType {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "I64")]
    I64,
}

impl StoredDType {
    fn bytes(self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::I64 => 8,
        }
    }

    fn contract(self) -> DType {
        match self {
            Self::Bf16 => DType::Bf16,
            Self::I64 => DType::I64,
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TensorHeader {
    dtype: StoredDType,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct TensorRange {
    name: String,
    header: TensorHeader,
    active: bool,
}

impl TensorRange {
    fn bytes(&self) -> u64 {
        let [start, end] = self.header.data_offsets;
        end - start
    }
}

struct Header {
    length_prefix: [u8; 8],
    json: Vec<u8>,
    tensors: Vec<TensorRange>,
}

impl Header {
    fn read(input: &mut impl Read, size: u64, asset: &Asset, active_only: bool) -> Result<Self> {
        let mut length_prefix = [0; 8];
        let invalid = |message| Failure::integrity(&asset.path, message);
        input
            .read_exact(&mut length_prefix)
            .map_err(|error| asset_error(&asset.path, error))?;
        let length = u64::from_le_bytes(length_prefix);
        if length == 0 || length > HEADER_LIMIT || length + 8 > size {
            return Err(invalid(
                "Safetensors header length is outside the shard or the 1 MiB limit",
            ));
        }
        let mut json = vec![0; length as usize];
        input
            .read_exact(&mut json)
            .map_err(|error| asset_error(&asset.path, error))?;
        if json.first() != Some(&b'{') {
            return Err(invalid("Safetensors header must start with a JSON object"));
        }

        let mut entries: BTreeMap<String, serde_json::Value> =
            decode_object(&json).map_err(|error| {
                Failure::integrity(&asset.path, format!("invalid Safetensors header: {error}"))
            })?;
        if let Some(metadata) = entries.remove("__metadata__")
            && serde_json::from_value::<BTreeMap<String, String>>(metadata).is_err()
        {
            return Err(invalid("invalid Safetensors metadata"));
        }

        let mut tensors = Vec::with_capacity(entries.len());
        let payload = size - 8 - length;
        for (name, value) in entries {
            let mismatch =
                |reason| Failure::integrity(&asset.path, format!("tensor {name}: {reason}"));
            let spec = asset
                .tensors
                .get(&name)
                .filter(|spec| !active_only || spec.active)
                .ok_or_else(|| mismatch("unexpected tensor"))?;
            if !value.is_object() {
                return Err(mismatch("expected a Safetensors tensor object"));
            }
            let header: TensorHeader = serde_json::from_value(value).map_err(|error| {
                Failure::integrity(&asset.path, format!("tensor {name}: {error}"))
            })?;
            if header.dtype.contract() != spec.tensor.dtype {
                return Err(mismatch("dtype does not match the pinned checkpoint"));
            }
            if !header
                .shape
                .iter()
                .copied()
                .eq(spec.tensor.shape.iter().map(|n| n.get()))
            {
                return Err(mismatch("shape does not match the pinned checkpoint"));
            }
            let [start, end] = header.data_offsets;
            let tensor_bytes = header
                .shape
                .iter()
                .try_fold(header.dtype.bytes(), |bytes, &n| bytes.checked_mul(n));
            if end > payload || tensor_bytes.is_none() || end.checked_sub(start) != tensor_bytes {
                return Err(mismatch("invalid payload range"));
            }
            tensors.push(TensorRange {
                name,
                header,
                active: spec.active,
            });
        }
        for (name, spec) in &asset.tensors {
            if (!active_only || spec.active) && !tensors.iter().any(|entry| entry.name == *name) {
                return Err(Failure::integrity(
                    &asset.path,
                    format!("missing expected tensor {name}"),
                ));
            }
        }
        tensors.sort_by_key(|tensor| tensor.header.data_offsets[0]);
        let mut end = 0;
        for tensor in &tensors {
            if tensor.header.data_offsets[0] != end {
                return Err(Failure::integrity(
                    &asset.path,
                    format!("gap or overlap before tensor {}", tensor.name),
                ));
            }
            end = tensor.header.data_offsets[1];
        }
        if end != payload {
            return Err(invalid("unexpected bytes after Safetensors tensors"));
        }
        Ok(Self {
            length_prefix,
            json,
            tensors,
        })
    }

    fn converted_json(&self) -> Vec<u8> {
        let mut offset = 0;
        let mut entries = BTreeMap::new();
        for tensor in self.tensors.iter().filter(|tensor| tensor.active) {
            let end = offset + tensor.bytes();
            entries.insert(
                &tensor.name,
                TensorHeader {
                    dtype: tensor.header.dtype,
                    shape: tensor.header.shape.clone(),
                    data_offsets: [offset, end],
                },
            );
            offset = end;
        }
        let mut json = serde_json::to_vec(&entries).expect("tensor header is serializable");
        let aligned = (8 + json.len()).next_multiple_of(64);
        json.resize(aligned - 8, b' ');
        json
    }
}

pub(crate) fn require_size(input: &File, path: &str, expected: u64) -> Result<()> {
    let actual = input
        .metadata()
        .map_err(|error| asset_error(path, error))?
        .len();
    if actual != expected {
        return Err(Failure::integrity(
            path,
            format!("size mismatch (expected {expected} bytes, found {actual})"),
        ));
    }
    Ok(())
}

/// Copy an original exactly, validating its header or index before streaming
/// and verifying its complete pinned digest before the caller can publish it.
pub(crate) fn import(
    input: &mut File,
    output: &File,
    asset: &Asset,
    catalog: &crate::catalog::Catalog,
    deadline: Deadline,
) -> Result<()> {
    let mut input = HashReader::new(input);
    let mut output = output;
    let mut remaining = asset.bytes;
    if !asset.tensors.is_empty() {
        let header = Header::read(&mut input, asset.bytes, asset, false)?;
        write(&mut output, &header.length_prefix, &asset.path)?;
        write(&mut output, &header.json, &asset.path)?;
        remaining -= 8 + header.json.len() as u64;
    } else if asset.path == crate::catalog::INDEX {
        // The size comes from the pinned catalog and was checked on open.
        let mut index = vec![0; asset.bytes as usize];
        input
            .read_exact(&mut index)
            .map_err(|error| asset_error(&asset.path, error))?;
        catalog.index_matches(&index)?;
        write(&mut output, &index, &asset.path)?;
        remaining = 0;
    }
    transfer(
        &mut input,
        &mut output,
        remaining,
        &asset.path,
        deadline,
        &mut vec![0; BUFFER_BYTES],
    )?;
    input.verify(&asset.path, &asset.sha256)
}

pub(crate) fn convert(
    input: &mut File,
    output: &File,
    asset: &Asset,
    deadline: Deadline,
) -> Result<(u64, Sha256)> {
    require_size(input, &asset.path, asset.bytes)?;
    let mut input = HashReader::new(input);
    let header = Header::read(&mut input, asset.bytes, asset, false)?;
    let json = header.converted_json();

    let mut output = HashWriter {
        file: output,
        digest: Hasher::new(),
        bytes: 0,
    };
    write(&mut output, &(json.len() as u64).to_le_bytes(), &asset.path)?;
    write(&mut output, &json, &asset.path)?;
    let mut buffer = vec![0; BUFFER_BYTES];
    for tensor in &header.tensors {
        let mut sink = io::sink();
        let writer: &mut dyn Write = if tensor.active {
            &mut output
        } else {
            &mut sink
        };
        transfer(
            &mut input,
            writer,
            tensor.bytes(),
            &asset.path,
            deadline,
            &mut buffer,
        )?;
    }
    input.verify(&asset.path, &asset.sha256)?;
    Ok((output.bytes, finish_hash(output.digest)))
}

pub(crate) fn verify(
    input: &mut File,
    path: &str,
    bytes: u64,
    hash: &Sha256,
    converted: Option<&Asset>,
    deadline: Deadline,
) -> Result<()> {
    require_size(input, path, bytes)?;
    let mut input = HashReader::new(input);
    let header_bytes = if let Some(asset) = converted {
        let header = Header::read(&mut input, bytes, asset, true)?;
        if header.json != header.converted_json() {
            return Err(Failure::integrity(
                path,
                "noncanonical converted Safetensors header",
            ));
        }
        8 + header.json.len() as u64
    } else {
        0
    };
    transfer(
        &mut input,
        &mut io::sink(),
        bytes - header_bytes,
        path,
        deadline,
        &mut vec![0; BUFFER_BYTES],
    )?;
    input.verify(path, hash)
}

fn transfer(
    input: &mut impl Read,
    output: &mut (impl Write + ?Sized),
    mut bytes: u64,
    path: &str,
    deadline: Deadline,
    buffer: &mut [u8],
) -> Result<()> {
    while bytes > 0 {
        deadline.check()?;
        let length = bytes.min(buffer.len() as u64) as usize;
        let chunk = &mut buffer[..length];
        input.read_exact(chunk).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                Failure::integrity(path, "unexpected EOF in payload")
            } else {
                asset_error(path, error)
            }
        })?;
        write(output, chunk, path)?;
        bytes -= length as u64;
    }
    Ok(())
}

fn write(output: &mut (impl Write + ?Sized), bytes: &[u8], path: &str) -> Result<()> {
    output
        .write_all(bytes)
        .map_err(|error| Failure::io(&format!("write {path}"), error).at(path))
}

struct HashReader<R> {
    inner: R,
    digest: Hasher,
}

impl<R: Read> HashReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            digest: Hasher::new(),
        }
    }

    fn verify(mut self, path: &str, expected: &Sha256) -> Result<()> {
        let mut extra = [0];
        if self
            .read(&mut extra)
            .map_err(|error| asset_error(path, error))?
            != 0
        {
            return Err(Failure::integrity(path, "unexpected trailing data"));
        }
        let actual = finish_hash(self.digest);
        if &actual != expected {
            return Err(Failure::integrity(
                path,
                format!(
                    "SHA-256 mismatch (expected {}, found {})",
                    expected.as_str(),
                    actual.as_str()
                ),
            ));
        }
        Ok(())
    }
}

impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let bytes = self.inner.read(buffer)?;
        self.digest.update(&buffer[..bytes]);
        Ok(bytes)
    }
}

struct HashWriter<'a> {
    file: &'a File,
    digest: Hasher,
    bytes: u64,
}

impl Write for HashWriter<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let bytes = self.file.write(buffer)?;
        self.digest.update(&buffer[..bytes]);
        self.bytes += bytes as u64;
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn finish_hash(digest: Hasher) -> Sha256 {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").expect("write to string");
    }
    Sha256::new(hex).expect("SHA-256 encoding")
}
