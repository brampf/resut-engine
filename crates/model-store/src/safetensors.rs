//! Bounded Safetensors ingestion and little-endian conversion.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Write},
    mem::MaybeUninit,
    os::unix::fs::{FileExt, PermissionsExt},
    sync::Mutex,
};

use resut_contracts::{DType, Sha256, json::decode_object};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256 as Hasher};

use crate::{
    Failure, Result,
    catalog::Asset,
    files::{Deadline, asset_error},
    progress::{self, Phase},
    verification::{self, Identity},
};

const HEADER_LIMIT: u64 = 1024 * 1024;
pub(crate) const BUFFER_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
enum StoredDType {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "I64")]
    I64,
}

impl StoredDType {
    fn bytes(self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }

    fn contract(self) -> DType {
        match self {
            Self::Bf16 => DType::Bf16,
            Self::F32 => DType::F32,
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
    cast_to_bf16: bool,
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
            let dtype = if active_only {
                spec.converted_dtype()
            } else {
                spec.tensor.dtype
            };
            if header.dtype.contract() != dtype {
                return Err(mismatch(if active_only {
                    "dtype does not match the pinned conversion"
                } else {
                    "dtype does not match the pinned checkpoint"
                }));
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
                cast_to_bf16: spec.cast_to_bf16,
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
        #[derive(Serialize)]
        #[serde(untagged)]
        enum Entry<'a> {
            Tensor(TensorHeader),
            Metadata(BTreeMap<&'a str, &'static str>),
        }

        let mut offset = 0;
        let mut entries = BTreeMap::new();
        let mut casts = BTreeMap::new();
        for tensor in self.tensors.iter().filter(|tensor| tensor.active) {
            let dtype = if tensor.cast_to_bf16 {
                casts.insert(tensor.name.as_str(), "F32->BF16");
                StoredDType::Bf16
            } else {
                tensor.header.dtype
            };
            let end = offset + tensor.bytes() / tensor.header.dtype.bytes() * dtype.bytes();
            entries.insert(
                tensor.name.clone(),
                Entry::Tensor(TensorHeader {
                    dtype,
                    shape: tensor.header.shape.clone(),
                    data_offsets: [offset, end],
                }),
            );
            offset = end;
        }
        if !casts.is_empty() {
            entries.insert("__metadata__".into(), Entry::Metadata(casts));
        }
        let mut json = serde_json::to_vec(&entries).expect("tensor header is serializable");
        let aligned = (8 + json.len()).next_multiple_of(64);
        json.resize(aligned - 8, b' ');
        json
    }
}

pub(crate) enum ReadMode {
    Mapped,
    Buffered,
    Converted(Identity),
    Shared(Box<SharedShard>),
}

impl ReadMode {
    pub(crate) fn shared(identity: Identity, asset: &Asset, deadline: Deadline) -> Self {
        Self::Shared(Box::new(SharedShard {
            identity: Mutex::new(identity),
            bytes: asset.bytes,
            sha256: asset.sha256.clone(),
            deadline,
        }))
    }
}

pub(crate) struct SharedShard {
    identity: Mutex<Identity>,
    bytes: u64,
    sha256: Sha256,
    deadline: Deadline,
}

impl SharedShard {
    fn read<T>(&self, file: &File, path: &str, mut read: impl FnMut() -> Result<T>) -> Result<T> {
        let expected = *self.identity.lock().unwrap();
        let result = read()?;
        let current = verification::refresh_shared_identity(file, path, expected, || {
            rehash_shared(file, path, self.bytes, &self.sha256, self.deadline)
        })?;
        if current == expected {
            return Ok(result);
        }

        // The first read may have overlapped the change. Use only a fresh
        // read fenced by the identity of the complete verified shard.
        drop(result);
        let result = read()?;
        if verification::file_identity(file, path)? != current {
            return Err(verification::shared_change(path));
        }
        let mut saved = self.identity.lock().unwrap();
        if *saved == expected {
            *saved = current;
        }
        Ok(result)
    }
}

/// Only a sealed store shard or an unlinked private clone exposes a mapping.
/// Shared descriptors are always read in bounded chunks with an identity fence.
pub struct WeightShard {
    file: File,
    mode: ReadMode,
    path: String,
    tensors: Vec<WeightRange>,
}

pub struct WeightRange {
    pub name: String,
    pub shape: Vec<i32>,
    pub start: u64,
    pub len: u64,
    pub dtype: DType,
    pub cast: bool,
}

impl WeightShard {
    pub(crate) fn open(file: File, asset: &Asset) -> Result<Option<Self>> {
        let metadata = file
            .metadata()
            .map_err(|error| asset_error(&asset.path, error))?;
        if metadata.permissions().mode() & 0o7777 != 0o400 {
            return Ok(None);
        }
        Self::parse(file, asset, true, ReadMode::Mapped).map(Some)
    }

    pub(crate) fn original(file: File, asset: &Asset, mode: ReadMode) -> Result<Self> {
        require_size(&file, &asset.path, asset.bytes)?;
        Self::parse(file, asset, false, mode)
    }

    pub(crate) fn converted_buffered(file: File, asset: &Asset) -> Result<Self> {
        let identity = verification::file_identity(&file, &asset.path)?;
        let shard = Self::parse(file, asset, true, ReadMode::Converted(identity))?;
        shard.check_conversion(identity)?;
        Ok(shard)
    }

    fn parse(file: File, asset: &Asset, converted: bool, mode: ReadMode) -> Result<Self> {
        let size = file
            .metadata()
            .map_err(|e| asset_error(&asset.path, e))?
            .len();
        let tensors = match &mode {
            ReadMode::Shared(shared) => shared.read(&file, &asset.path, || {
                Self::ranges(&mut PositionalReader::new(&file), size, asset, false, false)
            })?,
            _ => Self::ranges(
                &mut &file,
                size,
                asset,
                converted,
                matches!(mode, ReadMode::Mapped),
            )?,
        };
        Ok(Self {
            file,
            tensors,
            mode,
            path: asset.path.clone(),
        })
    }

    fn ranges(
        input: &mut impl Read,
        size: u64,
        asset: &Asset,
        converted: bool,
        mapped: bool,
    ) -> Result<Vec<WeightRange>> {
        let header = Header::read(input, size, asset, converted)?;
        let payload = 8 + header.json.len() as u64;
        header
            .tensors
            .into_iter()
            .filter(|t| t.active)
            .map(|tensor| {
                let start = payload + tensor.header.data_offsets[0];
                if mapped && (tensor.header.dtype != StoredDType::Bf16 || !start.is_multiple_of(2))
                {
                    return Err(Failure::integrity(&asset.path, "invalid mapped BF16 range"));
                }
                let len = tensor.bytes();
                let shape = tensor
                    .header
                    .shape
                    .into_iter()
                    .map(i32::try_from)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|error| Failure::integrity(&asset.path, error))?;
                Ok(WeightRange {
                    name: tensor.name,
                    shape,
                    start,
                    len,
                    dtype: tensor.header.dtype.contract(),
                    cast: !converted && tensor.cast_to_bf16,
                })
            })
            .collect()
    }

    pub fn mapped_file(&self) -> Option<&File> {
        matches!(self.mode, ReadMode::Mapped).then_some(&self.file)
    }

    pub fn tensors(&self) -> &[WeightRange] {
        &self.tensors
    }

    /// Accumulate privately, reusing the supplied capacity if a read must restart.
    pub fn read_tensor<T>(
        &self,
        index: usize,
        mut values: Vec<T>,
        mut append: impl FnMut(&mut Vec<T>, &[u8]),
    ) -> Result<Vec<T>> {
        let tensor = &self.tensors[index];
        let mut chunk = vec![0; tensor.len.min(BUFFER_BYTES as u64) as usize];
        self.read_checked(|| {
            values.clear();
            let mut at = 0;
            while at < tensor.len {
                let n = (tensor.len - at).min(chunk.len() as u64) as usize;
                let bytes = &mut chunk[..n];
                self.file
                    .read_exact_at(bytes, tensor.start + at)
                    .map_err(|e| asset_error(&self.path, e))?;
                append(
                    &mut values,
                    if tensor.cast {
                        cast_f32_to_bf16(bytes)
                    } else {
                        bytes
                    },
                );
                at += n as u64;
            }
            Ok(())
        })?;
        Ok(values)
    }

    /// Fill a private, potentially uninitialized allocation with the exact source bits.
    /// The caller must discard the whole destination on error.
    pub fn read_tensor_into(&self, index: usize, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        let tensor = &self.tensors[index];
        if tensor.cast || dst.len() as u64 != tensor.len {
            return Err(Failure::integrity(
                &self.path,
                "invalid direct weight destination",
            ));
        }
        self.read_checked(|| self.fill(tensor.start, dst))
    }

    fn fill(&self, mut offset: u64, mut dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        while !dst.is_empty() {
            let count = dst.len().min(8 << 20);
            let read = match rustix::io::pread(&self.file, &mut dst[..count], offset) {
                Ok((bytes, _)) if !bytes.is_empty() => bytes.len(),
                Ok(_) => {
                    return Err(asset_error(
                        &self.path,
                        io::Error::from(io::ErrorKind::UnexpectedEof),
                    ));
                }
                Err(rustix::io::Errno::INTR) => continue,
                Err(error) => return Err(asset_error(&self.path, io::Error::from(error))),
            };
            dst = &mut dst[read..];
            offset += read as u64;
        }
        Ok(())
    }

    fn read_checked(&self, mut read: impl FnMut() -> Result<()>) -> Result<()> {
        match &self.mode {
            ReadMode::Shared(shared) => shared.read(&self.file, &self.path, read),
            ReadMode::Converted(identity) => {
                read()?;
                self.check_conversion(*identity)
            }
            ReadMode::Mapped | ReadMode::Buffered => read(),
        }
    }

    fn check_conversion(&self, identity: Identity) -> Result<()> {
        if verification::file_identity(&self.file, &self.path)? != identity {
            return Err(Failure::integrity(
                &self.path,
                "conversion changed while loading",
            ));
        }
        Ok(())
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
    mut output: impl Write,
    asset: &Asset,
    catalog: &crate::catalog::Catalog,
    deadline: Deadline,
) -> Result<()> {
    let mut input = HashReader::new(input);
    let mut remaining = asset.bytes;
    if !asset.tensors.is_empty() {
        let header = Header::read(&mut input, asset.bytes, asset, false)?;
        write(&mut output, &header.length_prefix, &asset.path)?;
        write(&mut output, &header.json, &asset.path)?;
        remaining -= 8 + header.json.len() as u64;
    } else if catalog.is_index(&asset.path) {
        // The size comes from the pinned catalog and was checked on open.
        let mut index = vec![0; asset.bytes as usize];
        input
            .read_exact(&mut index)
            .map_err(|error| asset_error(&asset.path, error))?;
        catalog.index_matches(&asset.path, &index)?;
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
        false,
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
            tensor.cast_to_bf16,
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
    verify_bytes(input, path, bytes, hash, converted, deadline)
}

pub(crate) fn rehash_shared(
    file: &File,
    path: &str,
    bytes: u64,
    hash: &Sha256,
    deadline: Deadline,
) -> Result<()> {
    deadline.check()?;
    progress::begin(Phase::Rehash, path, bytes);
    let result = verify_bytes(
        PositionalReader::new(file),
        path,
        bytes,
        hash,
        None,
        deadline,
    );
    result.map_err(|error| {
        if error.code == resut_contracts::ErrorCode::IntegrityFailed {
            verification::shared_change(path)
        } else {
            error
        }
    })?;
    deadline.check()
}

fn verify_bytes(
    input: impl Read,
    path: &str,
    bytes: u64,
    hash: &Sha256,
    converted: Option<&Asset>,
    deadline: Deadline,
) -> Result<()> {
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
        false,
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
    cast_to_bf16: bool,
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
        let output_bytes = if cast_to_bf16 {
            cast_f32_to_bf16(chunk)
        } else {
            chunk
        };
        write(output, output_bytes, path)?;
        bytes -= length as u64;
    }
    Ok(())
}

fn cast_f32_to_bf16(bytes: &mut [u8]) -> &[u8] {
    debug_assert_eq!(bytes.len() % 4, 0);
    for read in (0..bytes.len()).step_by(4) {
        let bits = u32::from_le_bytes(bytes[read..read + 4].try_into().unwrap());
        let rounded = if f32::from_bits(bits).is_nan() {
            // Preserve sign and high payload bits, and quiet the NaN.
            (bits >> 16) | 0x0040
        } else {
            // Add half a BF16 ULP minus one, plus the retained low bit for ties to even.
            bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16
        };
        let write = read / 2;
        bytes[write..write + 2].copy_from_slice(&(rounded as u16).to_le_bytes());
    }
    &bytes[..bytes.len() / 2]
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

struct PositionalReader<'a> {
    file: &'a File,
    offset: u64,
}

impl<'a> PositionalReader<'a> {
    fn new(file: &'a File) -> Self {
        Self { file, offset: 0 }
    }
}

impl Read for PositionalReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let bytes = self.file.read_at(buf, self.offset)?;
        self.offset += bytes as u64;
        Ok(bytes)
    }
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
        crate::progress::advance(bytes as u64);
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

pub(crate) fn finish_hash(digest: Hasher) -> Sha256 {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").expect("write to string");
    }
    Sha256::new(hex).expect("SHA-256 encoding")
}

#[test]
fn direct_read_reports_positional_io_failure() {
    let path = tempfile::NamedTempFile::new().unwrap();
    let file = File::options().write(true).open(path.path()).unwrap();
    let shard = WeightShard {
        file,
        mode: ReadMode::Buffered,
        path: "transformer/test.safetensors".into(),
        tensors: vec![WeightRange {
            name: "weights".into(),
            shape: vec![1],
            start: 0,
            len: 2,
            dtype: DType::Bf16,
            cast: false,
        }],
    };
    let error = shard
        .read_tensor_into(0, &mut [MaybeUninit::uninit(); 2])
        .unwrap_err();
    assert_eq!(
        error.structured().code,
        resut_contracts::ErrorCode::ExecutionFailed
    );
    assert!(error.to_string().contains("transformer/test.safetensors"));
}

#[test]
#[ignore = "set RESUT_FLUX3_SNAPSHOT to the pinned authorized snapshot (headers and small files only)"]
fn flux3_snapshot_headers() {
    use crate::{FLUX3, catalog::Catalog, files::Source};
    let snapshot = std::path::PathBuf::from(std::env::var_os("RESUT_FLUX3_SNAPSHOT").unwrap());
    let source = Source::open(&snapshot, &FLUX3).unwrap();
    let catalog = Catalog::pinned(&FLUX3);
    let mut payload = 0;
    let mut overhead = 0;
    let mut indexes = 0;
    for asset in &catalog.assets {
        let mut file = source.read(asset).unwrap();
        require_size(&file, &asset.path, asset.bytes).unwrap();
        if !asset.path.ends_with(".safetensors") {
            assert!(asset.bytes < 8 * 1024 * 1024);
            let mut data = Vec::new();
            import(&mut file, &mut data, asset, &catalog, Deadline::start()).unwrap();
            if catalog.is_index(&asset.path) {
                indexes += 1;
                let mut index: serde_json::Value = serde_json::from_slice(&data).unwrap();
                let rejected = |index: &serde_json::Value| {
                    let bytes = serde_json::to_vec(index).unwrap();
                    assert!(catalog.index_matches(&asset.path, &bytes).is_err());
                };
                let mut wrong_size = index.clone();
                wrong_size["metadata"]["total_size"] = 0.into();
                rejected(&wrong_size);
                let map = index["weight_map"].as_object_mut().unwrap();
                *map.values_mut().next().unwrap() = "wrong.safetensors".into();
                rejected(&index);
            }
            continue;
        }
        let header = Header::read(&mut file, asset.bytes, asset, false).unwrap();
        if asset.has_active_tensors() {
            let bytes: u64 = header
                .tensors
                .iter()
                .filter(|t| t.active)
                .map(TensorRange::bytes)
                .sum();
            let prefix = header.converted_json().len() as u64 + 8;
            println!("{}: {bytes} payload + {prefix} header", asset.path);
            payload += bytes;
            overhead += prefix;
        }
    }
    assert_eq!(indexes, 2);
    assert_eq!(payload, 17_192_461_452);
    assert_eq!(payload + overhead, 17_192_561_420);
}

#[cfg(test)]
pub(crate) fn compare_to_conversion(
    catalog: &crate::catalog::Catalog,
    hub: &std::path::Path,
    root: &std::path::Path,
) {
    use crate::{
        files::{Directory, Source},
        hub::Snapshot,
        verification::Cache,
    };
    use std::io::{Seek, SeekFrom};
    let cache = Cache {
        root,
        store: root,
        hub: Some(hub),
        rehash: true,
    };
    let verified = Snapshot::verified(&cache, catalog, Deadline::start()).unwrap();
    let weights = verified
        .weights(&Directory::absolute(root, true).unwrap().unwrap(), catalog)
        .unwrap();
    let source = Source::cache(hub, catalog.bundle).unwrap();
    let mut count = 0;
    for asset in catalog.assets.iter().filter(|a| a.has_active_tensors()) {
        let shard = weights
            .shards(asset.role)
            .find(|s| s.path == asset.path)
            .unwrap();
        let mut original = source.read(asset).unwrap();
        let mut converted = tempfile::tempfile_in(root).unwrap();
        let (size, _) = convert(&mut original, &converted, asset, Deadline::start()).unwrap();
        converted.rewind().unwrap();
        let header = Header::read(&mut converted, size, asset, true).unwrap();
        assert_eq!(header.tensors.len(), shard.tensors.len());
        let mut buffer = vec![0; BUFFER_BYTES];
        for (index, (range, tensor)) in shard.tensors.iter().zip(header.tensors).enumerate() {
            assert_eq!(tensor.name, range.name);
            assert_eq!(
                asset.tensors[&range.name].converted_dtype(),
                tensor.header.dtype.contract()
            );
            let start = 8 + header.json.len() as u64 + tensor.header.data_offsets[0];
            converted.seek(SeekFrom::Start(start)).unwrap();
            shard
                .read_tensor(index, Vec::<u8>::new(), |_, bytes| {
                    let expected = &mut buffer[..bytes.len()];
                    converted.read_exact(expected).unwrap();
                    assert!(expected == bytes, "{}: {} differs", asset.path, range.name);
                })
                .unwrap();
            assert_eq!(converted.stream_position().unwrap(), start + tensor.bytes());
            count += 1;
        }
    }
    assert_eq!(
        count,
        catalog
            .assets
            .iter()
            .flat_map(|a| a.tensors.values())
            .filter(|t| t.active)
            .count()
    );
    println!(
        "{}: {count} active tensors identical",
        catalog.bundle.pipeline
    );
}

#[test]
#[ignore = "reads all three authorized snapshots and writes one temporary converted shard at a time"]
fn real_cache_active_tensors() {
    let hub = crate::download::cache_root().unwrap();
    let temp = tempfile::tempdir().unwrap();
    for bundle in [&crate::FLUX, &crate::Z_IMAGE, &crate::FLUX3] {
        compare_to_conversion(
            &crate::catalog::Catalog::pinned(bundle),
            &hub,
            &temp.path().canonicalize().unwrap(),
        );
    }
}
