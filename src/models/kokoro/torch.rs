//! A small, safe reader for PyTorch checkpoints written by `torch.save`.
//!
//! A checkpoint is a zip archive (`<name>/data.pkl`, `<name>/data/<key>`, …).
//! `data.pkl` is a pickle program. Instead of running it, a restricted
//! virtual machine interprets the handful of opcodes `torch.save` emits for
//! nested dictionaries of tensors and accepts exactly these globals:
//! `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`,
//! `torch._utils._rebuild_parameter` and the typed storages
//! (`torch.FloatStorage`, …). Anything else is rejected, so a malicious file
//! cannot execute code. Shared mutable references, which state dicts never
//! use, are not modelled.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use crate::error::{Error, Result};

/// Element types of a tensor storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}

impl Dtype {
    fn from_storage(name: &str) -> Option<Self> {
        Some(match name {
            "DoubleStorage" => Self::F64,
            "FloatStorage" => Self::F32,
            "HalfStorage" => Self::F16,
            "BFloat16Storage" => Self::BF16,
            "LongStorage" => Self::I64,
            "IntStorage" => Self::I32,
            "ShortStorage" => Self::I16,
            "CharStorage" => Self::I8,
            "ByteStorage" => Self::U8,
            "BoolStorage" => Self::Bool,
            _ => return None,
        })
    }

    /// Bytes per element.
    pub(crate) fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

/// A dense, row-major, little-endian tensor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Tensor {
    /// The values as `f32`, converting from any floating-point type.
    pub(crate) fn to_f32(&self) -> Result<Vec<f32>> {
        let chunks = |n: usize| self.data.chunks_exact(n);
        Ok(match self.dtype {
            Dtype::F32 => chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            Dtype::F16 => chunks(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Dtype::BF16 => chunks(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Dtype::F64 => {
                chunks(8).map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32).collect()
            }
            other => return Err(Error::checkpoint(format!("expected a floating-point tensor, found {other:?}"))),
        })
    }
}

/// Where a tensor's elements live inside its storage.
#[derive(Clone, Debug, PartialEq)]
struct View {
    storage: String,
    dtype: Dtype,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Global {
    OrderedDict,
    RebuildTensor,
    RebuildParameter,
    Storage(Dtype),
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(Global),
    /// A storage reference: dtype and archive key.
    Storage(Dtype, String),
    Tensor(View),
}

impl Value {
    /// Containers nested inside this value: `0` for scalars. Every value the
    /// machine holds is at most [`MAX_DEPTH`] deep, so this recursion (and the
    /// recursive drop and [`flatten`]) stays shallow.
    fn depth(&self) -> usize {
        let deepest = |values: &mut dyn Iterator<Item = &Value>| values.map(Value::depth).max().unwrap_or(0);
        match self {
            Self::Tuple(items) | Self::List(items) => 1 + deepest(&mut items.iter()),
            Self::Dict(items) => 1 + deepest(&mut items.iter().flat_map(|(k, v)| [k, v])),
            _ => 0,
        }
    }

    /// Subtract what copying this value costs (one unit per value plus its
    /// bytes) from `budget`, stopping as soon as the budget is exhausted.
    fn charge(&self, budget: &mut usize) -> Result<()> {
        let own = 1 + match self {
            Self::Str(text) => text.len(),
            Self::Bytes(bytes) => bytes.len(),
            Self::Storage(_, key) => key.len(),
            Self::Tensor(view) => view.storage.len() + 2 * view.shape.len(),
            _ => 0,
        };
        *budget = budget.checked_sub(own).ok_or_else(|| bad("the pickle copies too much data"))?;
        match self {
            Self::Tuple(items) | Self::List(items) => items.iter().try_for_each(|item| item.charge(budget)),
            Self::Dict(items) => items.iter().try_for_each(|(k, v)| k.charge(budget).and_then(|()| v.charge(budget))),
            _ => Ok(()),
        }
    }
}

/// Deepest nesting of tuples, lists and dictionaries a pickle may build.
const MAX_DEPTH: usize = 64;
/// Total cost (see [`Value::charge`]) of the copies that memo reads, memo
/// writes and DUP may make. `kokoro-v1_0.pth` copies 77 550 units.
const MAX_COPIED: usize = 1 << 22;
/// Largest `data.pkl` accepted, in bytes (`kokoro-v1_0.pth` has 94 kB).
const MAX_PICKLE_BYTES: u64 = 64 << 20;
/// Largest storage accepted, in bytes.
const MAX_STORAGE_BYTES: u64 = 1 << 34;
/// Most elements in one tensor.
const MAX_ELEMENTS: usize = 1 << 31;
/// Tensors may share storages, but together they may not exceed this many
/// times the storage bytes actually read from the archive.
const MAX_SHARING: usize = 4;

fn bad(message: impl Into<String>) -> Error {
    Error::checkpoint(format!("PyTorch pickle: {}", message.into()))
}

/// Fail unless `items` can be placed inside one more container.
fn nestable(items: &[Value]) -> Result<()> {
    if items.iter().any(|item| item.depth() >= MAX_DEPTH) {
        return Err(bad(format!("objects nested more than {MAX_DEPTH} deep")));
    }
    Ok(())
}

/// Interprets the subset of the pickle protocol that `torch.save` uses.
struct Machine<'a> {
    code: &'a [u8],
    at: usize,
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<u32, Value>,
    /// What copies may still cost, starting at [`MAX_COPIED`].
    budget: usize,
}

impl<'a> Machine<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&end| end <= self.code.len()).ok_or_else(|| bad("truncated"))?;
        let bytes = &self.code[self.at..end];
        self.at = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().map_err(|_| bad("truncated"))?))
    }

    fn line(&mut self) -> Result<&'a str> {
        let rest = &self.code[self.at..];
        let end = rest.iter().position(|&b| b == b'\n').ok_or_else(|| bad("unterminated line"))?;
        self.at += end + 1;
        std::str::from_utf8(&rest[..end]).map_err(|_| bad("invalid text"))
    }

    fn string(&mut self, n: usize) -> Result<Value> {
        let bytes = self.take(n)?;
        Ok(Value::Str(String::from_utf8(bytes.to_vec()).map_err(|_| bad("invalid UTF-8"))?))
    }

    fn pop(&mut self) -> Result<Value> {
        self.stack.pop().ok_or_else(|| bad("stack underflow"))
    }

    fn top(&mut self) -> Result<&mut Value> {
        self.stack.last_mut().ok_or_else(|| bad("stack underflow"))
    }

    /// Everything pushed since the last MARK.
    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let mark = self.marks.pop().ok_or_else(|| bad("missing MARK"))?;
        if mark > self.stack.len() {
            return Err(bad("corrupt MARK"));
        }
        Ok(self.stack.split_off(mark))
    }

    /// Copy `value`, charging its cost to the copy budget. Values are copied
    /// rather than shared, so without the budget a few bytes of repeated memo
    /// reads could build an exponentially large object.
    fn copy(budget: &mut usize, value: &Value) -> Result<Value> {
        value.charge(budget)?;
        Ok(value.clone())
    }

    fn memo_get(&mut self, key: u32) -> Result<()> {
        let value = self.memo.get(&key).ok_or_else(|| bad(format!("memo {key} is unset")))?;
        let value = Self::copy(&mut self.budget, value)?;
        self.stack.push(value);
        Ok(())
    }

    fn memo_put(&mut self, key: u32) -> Result<()> {
        let value = self.stack.last().ok_or_else(|| bad("stack underflow"))?;
        let value = Self::copy(&mut self.budget, value)?;
        self.memo.insert(key, value);
        Ok(())
    }

    /// Push a tuple or list built from `items`.
    fn push_container(&mut self, items: Vec<Value>, list: bool) -> Result<()> {
        nestable(&items)?;
        self.stack.push(if list { Value::List(items) } else { Value::Tuple(items) });
        Ok(())
    }

    fn global(module: &str, name: &str) -> Result<Value> {
        let global = match (module, name) {
            ("collections", "OrderedDict") => Global::OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2") => Global::RebuildTensor,
            ("torch._utils", "_rebuild_parameter") => Global::RebuildParameter,
            ("torch", storage) => Global::Storage(
                Dtype::from_storage(storage).ok_or_else(|| bad(format!("unsupported storage torch.{storage}")))?,
            ),
            _ => return Err(bad(format!("refusing to load global {module}.{name}"))),
        };
        Ok(Value::Global(global))
    }

    fn set_items(&mut self, items: Vec<Value>) -> Result<()> {
        if !items.len().is_multiple_of(2) {
            return Err(bad("odd SETITEMS"));
        }
        nestable(&items)?;
        let Value::Dict(dict) = self.top()? else { return Err(bad("SETITEMS on a non-dict")) };
        let mut items = items.into_iter();
        while let (Some(key), Some(value)) = (items.next(), items.next()) {
            dict.push((key, value));
        }
        Ok(())
    }

    fn append(&mut self, items: Vec<Value>) -> Result<()> {
        nestable(&items)?;
        let Value::List(list) = self.top()? else { return Err(bad("APPEND on a non-list")) };
        list.extend(items);
        Ok(())
    }

    fn reduce(callable: Value, args: Value) -> Result<Value> {
        let (Value::Global(global), Value::Tuple(args)) = (callable, args) else {
            return Err(bad("REDUCE needs a global and a tuple"));
        };
        match (global, args.as_slice()) {
            (Global::OrderedDict, []) => Ok(Value::Dict(Vec::new())),
            (Global::RebuildTensor, [Value::Storage(dtype, storage), Value::Int(offset), size, stride, ..]) => {
                let dims = |v: &Value| -> Result<Vec<usize>> {
                    let Value::Tuple(items) = v else { return Err(bad("tensor size is not a tuple")) };
                    items
                        .iter()
                        .map(|item| match item {
                            Value::Int(n) => usize::try_from(*n).map_err(|_| bad("negative dimension")),
                            _ => Err(bad("dimension is not an integer")),
                        })
                        .collect()
                };
                let (shape, stride) = (dims(size)?, dims(stride)?);
                if shape.len() != stride.len() {
                    return Err(bad("tensor size and stride differ in rank"));
                }
                let offset = usize::try_from(*offset).map_err(|_| bad("negative storage offset"))?;
                Ok(Value::Tensor(View { storage: storage.clone(), dtype: *dtype, offset, shape, stride }))
            }
            (Global::RebuildParameter, [tensor @ Value::Tensor(_), ..]) => Ok(tensor.clone()),
            (global, _) => Err(bad(format!("unsupported call of {global:?}"))),
        }
    }

    fn persistent(id: Value) -> Result<Value> {
        let Value::Tuple(parts) = id else { return Err(bad("persistent id is not a tuple")) };
        match parts.as_slice() {
            [Value::Str(kind), Value::Global(Global::Storage(dtype)), Value::Str(key), _location, _size]
                if kind == "storage" =>
            {
                Ok(Value::Storage(*dtype, key.clone()))
            }
            _ => Err(bad("unsupported persistent id")),
        }
    }

    fn run(code: &'a [u8]) -> Result<Value> {
        let mut vm =
            Machine { code, at: 0, stack: Vec::new(), marks: Vec::new(), memo: HashMap::new(), budget: MAX_COPIED };
        loop {
            let op = vm.u8()?;
            match op {
                0x80 => {
                    // PROTO
                    if vm.u8()? > 5 {
                        return Err(bad("unsupported protocol"));
                    }
                }
                0x95 => {
                    // FRAME
                    vm.u64()?;
                }
                b'.' => return vm.pop(),
                b'(' => vm.marks.push(vm.stack.len()),
                b'0' => drop(vm.pop()?),
                b'2' => {
                    // DUP
                    let top = Self::copy(&mut vm.budget, vm.stack.last().ok_or_else(|| bad("stack underflow"))?)?;
                    vm.stack.push(top);
                }
                b'N' => vm.stack.push(Value::None),
                0x88 => vm.stack.push(Value::Bool(true)),
                0x89 => vm.stack.push(Value::Bool(false)),
                b'J' => {
                    let v = vm.u32()? as i32;
                    vm.stack.push(Value::Int(i64::from(v)));
                }
                b'K' => {
                    let v = vm.u8()?;
                    vm.stack.push(Value::Int(i64::from(v)));
                }
                b'M' => {
                    let v = vm.u16()?;
                    vm.stack.push(Value::Int(i64::from(v)));
                }
                0x8a => {
                    // LONG1
                    let n = usize::from(vm.u8()?);
                    if n > 8 {
                        return Err(bad("integer too large"));
                    }
                    let bytes = vm.take(n)?;
                    let fill = if bytes.last().is_some_and(|b| b & 0x80 != 0) { 0xff } else { 0 };
                    let mut buf = [fill; 8];
                    buf[..n].copy_from_slice(bytes);
                    vm.stack.push(Value::Int(i64::from_le_bytes(buf)));
                }
                b'G' => {
                    let v = f64::from_be_bytes(vm.u64()?.to_le_bytes());
                    vm.stack.push(Value::Float(v));
                }
                b'X' => {
                    let n = vm.u32()? as usize;
                    let s = vm.string(n)?;
                    vm.stack.push(s);
                }
                0x8c => {
                    // SHORT_BINUNICODE
                    let n = usize::from(vm.u8()?);
                    let s = vm.string(n)?;
                    vm.stack.push(s);
                }
                b'U' | b'C' => {
                    // SHORT_BINSTRING, SHORT_BINBYTES
                    let n = usize::from(vm.u8()?);
                    let bytes = vm.take(n)?.to_vec();
                    vm.stack.push(Value::Bytes(bytes));
                }
                b'T' | b'B' => {
                    // BINSTRING, BINBYTES
                    let n = vm.u32()? as usize;
                    let bytes = vm.take(n)?.to_vec();
                    vm.stack.push(Value::Bytes(bytes));
                }
                b')' => vm.stack.push(Value::Tuple(Vec::new())),
                b't' => {
                    let items = vm.pop_mark()?;
                    vm.push_container(items, false)?;
                }
                0x85..=0x87 => {
                    let n = usize::from(op - 0x84);
                    if vm.stack.len() < n {
                        return Err(bad("stack underflow"));
                    }
                    let items = vm.stack.split_off(vm.stack.len() - n);
                    vm.push_container(items, false)?;
                }
                b']' => vm.stack.push(Value::List(Vec::new())),
                b'l' => {
                    let items = vm.pop_mark()?;
                    vm.push_container(items, true)?;
                }
                b'a' => {
                    let item = vm.pop()?;
                    vm.append(vec![item])?;
                }
                b'e' => {
                    let items = vm.pop_mark()?;
                    vm.append(items)?;
                }
                b'}' => vm.stack.push(Value::Dict(Vec::new())),
                b'd' => {
                    let items = vm.pop_mark()?;
                    vm.stack.push(Value::Dict(Vec::new()));
                    vm.set_items(items)?;
                }
                b's' => {
                    let value = vm.pop()?;
                    let key = vm.pop()?;
                    vm.set_items(vec![key, value])?;
                }
                b'u' => {
                    let items = vm.pop_mark()?;
                    vm.set_items(items)?;
                }
                b'q' => {
                    let key = u32::from(vm.u8()?);
                    vm.memo_put(key)?;
                }
                b'r' => {
                    let key = vm.u32()?;
                    vm.memo_put(key)?;
                }
                0x94 => {
                    // MEMOIZE
                    let key = vm.memo.len() as u32;
                    vm.memo_put(key)?;
                }
                b'h' => {
                    let key = u32::from(vm.u8()?);
                    vm.memo_get(key)?;
                }
                b'j' => {
                    let key = vm.u32()?;
                    vm.memo_get(key)?;
                }
                b'c' => {
                    let module = vm.line()?;
                    let name = vm.line()?;
                    vm.stack.push(Self::global(module, name)?);
                }
                0x93 => {
                    // STACK_GLOBAL
                    let (Value::Str(name), Value::Str(module)) = (vm.pop()?, vm.pop()?) else {
                        return Err(bad("STACK_GLOBAL needs two strings"));
                    };
                    vm.stack.push(Self::global(&module, &name)?);
                }
                b'R' => {
                    let args = vm.pop()?;
                    let callable = vm.pop()?;
                    vm.stack.push(Self::reduce(callable, args)?);
                }
                b'Q' => {
                    let id = vm.pop()?;
                    vm.stack.push(Self::persistent(id)?);
                }
                b'b' => {
                    // BUILD: an OrderedDict state dict carries `_metadata`; ignore it.
                    let _state = vm.pop()?;
                    if !matches!(vm.top()?, Value::Dict(_)) {
                        return Err(bad("BUILD on an unsupported object"));
                    }
                }
                other => return Err(bad(format!("unsupported opcode 0x{other:02x}"))),
            }
        }
    }
}

/// Flatten nested dictionaries of tensors into dotted names.
fn flatten(prefix: &str, value: Value, views: &mut Vec<(String, View)>) -> Result<()> {
    match value {
        Value::Tensor(view) => views.push((prefix.to_string(), view)),
        Value::Dict(items) => {
            for (key, value) in items {
                let Value::Str(key) = key else { return Err(bad("dictionary key is not a string")) };
                let name = if prefix.is_empty() { key } else { format!("{prefix}.{key}") };
                flatten(&name, value, views)?;
            }
        }
        // Training state such as epoch counters is not needed.
        Value::None | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_) => {}
        _ => return Err(bad(format!("unexpected object at {prefix:?}"))),
    }
    Ok(())
}

/// Bytes of the dense copy of `view`, after checking that every element lies
/// inside a storage of `available` bytes. Nothing is allocated.
fn dense_bytes(view: &View, available: usize) -> Result<usize> {
    let too_large = || bad(format!("tensor in storage {} is too large", view.storage));
    let count = view
        .shape
        .iter()
        .try_fold(1usize, |count, &n| count.checked_mul(n))
        .filter(|&count| count <= MAX_ELEMENTS)
        .ok_or_else(too_large)?;
    if count == 0 {
        return Ok(0);
    }
    let size = view.dtype.size();
    // Index of the last element: offset + Σ (n - 1) · stride.
    let last = view.shape.iter().zip(&view.stride).try_fold(view.offset, |last, (&n, &stride)| {
        (n - 1).checked_mul(stride).and_then(|step| last.checked_add(step))
    });
    let end = last.and_then(|last| last.checked_add(1)).and_then(|end| end.checked_mul(size)).ok_or_else(too_large)?;
    if end > available {
        return Err(bad(format!("tensor in storage {} is out of bounds", view.storage)));
    }
    // A view may not be larger than its storage (no overlapping strides), so
    // a tiny storage cannot be broadcast into a huge tensor.
    let bytes = count * size;
    if bytes > available {
        return Err(bad(format!("tensor in storage {} overlaps itself", view.storage)));
    }
    Ok(bytes)
}

/// Copy a strided view out of its storage into a dense tensor.
fn materialize(view: &View, storage: &[u8]) -> Result<Tensor> {
    let size = view.dtype.size();
    let bytes = dense_bytes(view, storage.len())?;
    let count = bytes / size;
    let mut data = Vec::with_capacity(bytes);
    if count > 0 {
        let contiguous = view
            .shape
            .iter()
            .zip(&view.stride)
            .rev()
            .try_fold(1, |expect, (&n, &s)| (n == 1 || s == expect).then_some(expect * n));
        if contiguous.is_some() {
            data.extend_from_slice(&storage[view.offset * size..(view.offset + count) * size]);
        } else {
            let mut index = vec![0usize; view.shape.len()];
            for _ in 0..count {
                let at = view.offset + index.iter().zip(&view.stride).map(|(i, s)| i * s).sum::<usize>();
                data.extend_from_slice(&storage[at * size..(at + 1) * size]);
                for axis in (0..index.len()).rev() {
                    index[axis] += 1;
                    if index[axis] < view.shape[axis] {
                        break;
                    }
                    index[axis] = 0;
                }
            }
        }
    }
    Ok(Tensor { dtype: view.dtype, shape: view.shape.clone(), data })
}

/// Read every tensor of a `torch.save` archive. Nested dictionaries become
/// dotted names; a bare tensor gets the empty name.
pub(crate) fn read(path: &Path) -> Result<Vec<(String, Tensor)>> {
    let file = BufReader::new(File::open(path)?);
    read_archive(file).map_err(|e| match e {
        Error::InvalidCheckpoint(reason) => Error::checkpoint(format!("{}: {reason}", path.display())),
        other => other,
    })
}

fn read_archive(reader: impl Read + Seek) -> Result<Vec<(String, Tensor)>> {
    let zip_error = |e: zip::result::ZipError| bad(format!("not a torch.save zip archive: {e}"));
    let mut archive = zip::ZipArchive::new(reader).map_err(zip_error)?;
    let mut root = None;
    for name in archive.file_names() {
        let name = name.map_err(zip_error)?;
        if let Some(prefix) = name.strip_suffix("/data.pkl")
            && !prefix.is_empty()
            && !prefix.contains('/')
        {
            root = Some(prefix.to_owned());
            break;
        }
    }
    let root = root.ok_or_else(|| bad("no data.pkl in the archive"))?;
    let mut entry = |name: &str, limit: u64| -> Result<Vec<u8>> {
        let file = archive.by_name(&format!("{root}/{name}")).map_err(zip_error)?;
        read_limited(file, limit).map_err(|e| match e {
            Error::InvalidCheckpoint(reason) => bad(format!("{name}: {reason}")),
            other => other,
        })
    };
    if let Ok(order) = entry("byteorder", 16)
        && order != b"little"
    {
        return Err(bad("big-endian checkpoints are not supported"));
    }
    let program = entry("data.pkl", MAX_PICKLE_BYTES)?;
    let mut views = Vec::new();
    flatten("", Machine::run(&program)?, &mut views)?;
    let mut storages: HashMap<String, Vec<u8>> = HashMap::new();
    let (mut read, mut produced) = (0usize, 0usize);
    let mut tensors = Vec::with_capacity(views.len());
    for (name, view) in views {
        if !storages.contains_key(&view.storage) {
            if view.storage.contains(['/', '\\']) || view.storage.contains("..") {
                return Err(bad("invalid storage key"));
            }
            let bytes = entry(&format!("data/{}", view.storage), MAX_STORAGE_BYTES)?;
            read = read.saturating_add(bytes.len());
            storages.insert(view.storage.clone(), bytes);
        }
        let storage = &storages[&view.storage];
        produced = produced.saturating_add(dense_bytes(&view, storage.len())?);
        if produced > read.saturating_mul(MAX_SHARING) {
            return Err(bad("tensors share storages too often"));
        }
        tensors.push((name, materialize(&view, storage)?));
    }
    Ok(tensors)
}

/// Read at most `limit` bytes. The size in the zip header is not trusted:
/// the buffer grows with the data actually read.
fn read_limited(reader: impl Read, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(bad(format!("entry exceeds {limit} bytes")));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-tensor pickle like `torch.save(torch.arange(6.).reshape(2, 3).t(), …)` emits.
    fn program(global: &str, offset: u8, shape: (u8, u8), stride: (u8, u8)) -> Vec<u8> {
        let mut p = vec![0x80, 2];
        p.extend_from_slice(b"}q\x00(X\x01\x00\x00\x00wq\x01");
        p.extend_from_slice(format!("c{global}\nq\x02((X\x07\x00\x00\x00storageq\x03").as_bytes());
        p.extend_from_slice(b"ctorch\nFloatStorage\nq\x04X\x01\x00\x00\x000q\x05X\x03\x00\x00\x00cpuq\x06K\x06tq\x07Q");
        p.extend_from_slice(&[b'K', offset, b'K', shape.0, b'K', shape.1, 0x86, b'K', stride.0, b'K', stride.1, 0x86]);
        p.extend_from_slice(b"\x89ccollections\nOrderedDict\n)Rtq\x08R");
        p.extend_from_slice(b"X\x05\x00\x00\x00epochK\x07u.");
        p
    }

    fn archive(pickle: &[u8], storage: &[u8]) -> std::io::Cursor<Vec<u8>> {
        use std::io::Write;
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for (name, bytes) in [("w/data.pkl", pickle), ("w/byteorder", b"little".as_slice()), ("w/data/0", storage)] {
            zip.start_file(name, options).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
        cursor.set_position(0);
        cursor
    }

    fn storage() -> Vec<u8> {
        (0..6).flat_map(|v| (v as f32).to_le_bytes()).collect()
    }

    /// `{"w": tensor}` with any offset, shape and stride, as 64-bit integers.
    fn tensor_program(offset: i64, shape: &[i64], stride: &[i64]) -> Vec<u8> {
        let int = |p: &mut Vec<u8>, v: i64| {
            p.extend_from_slice(&[0x8a, 8]);
            p.extend_from_slice(&v.to_le_bytes());
        };
        let tuple = |p: &mut Vec<u8>, values: &[i64]| {
            p.push(b'(');
            for &v in values {
                int(p, v);
            }
            p.push(b't');
        };
        let mut p =
            b"\x80\x02}(X\x01\x00\x00\x00wctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storage".to_vec();
        p.extend_from_slice(b"ctorch\nFloatStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x06tQ");
        int(&mut p, offset);
        tuple(&mut p, shape);
        tuple(&mut p, stride);
        p.extend_from_slice(b"\x89ccollections\nOrderedDict\n)RtRu.");
        p
    }

    fn error(result: Result<impl std::fmt::Debug>) -> String {
        result.unwrap_err().to_string()
    }

    /// Huge or overflowing shapes, strides and offsets fail before anything
    /// is allocated (this used to abort with a 4.6e18-byte allocation).
    #[test]
    fn huge_tensors_fail_before_allocating() {
        let read = |offset, shape: &[i64], stride: &[i64]| {
            read_archive(archive(&tensor_program(offset, shape, stride), &storage()))
        };
        assert_eq!(read(0, &[2, 3], &[3, 1]).unwrap()[0].1.to_f32().unwrap(), [0., 1., 2., 3., 4., 5.]);
        assert!(error(read(0, &[1 << 40, 1 << 20], &[1 << 20, 1])).contains("too large"));
        assert!(error(read(0, &[1 << 31, 2], &[0, 0])).contains("too large"), "element cap");
        assert!(error(read(0, &[2, 2], &[1 << 62, 1])).contains("too large"), "stride overflow");
        assert!(error(read(i64::MAX, &[1], &[1])).contains("too large"), "offset overflow");
        assert!(error(read(1 << 62, &[1], &[1])).contains("too large"), "byte count overflow");
        assert!(error(read(1 << 61, &[1], &[1])).contains("out of bounds"));
        assert!(error(read(0, &[1 << 20], &[0])).contains("overlaps itself"), "broadcast of one element");
        assert!(error(read(0, &[3, 3], &[1, 1])).contains("overlaps itself"));
        assert!(error(read(0, &[-1], &[1])).contains("negative"));
        let empty = read(0, &[0, 1 << 40], &[1, 1]).unwrap();
        assert!(empty[0].1.data.is_empty());
    }

    /// Find the central directory record of `name` and overwrite its
    /// uncompressed size, and the local header's, with `size`.
    fn lie_about_size(zip: &mut [u8], name: &[u8], size: u32) {
        let mut patched = 0;
        for at in 0..zip.len().saturating_sub(46) {
            let (local, central) = (zip[at..].starts_with(b"PK\x03\x04"), zip[at..].starts_with(b"PK\x01\x02"));
            let (name_at, size_at) = if local {
                (at + 30, at + 22)
            } else if central {
                (at + 46, at + 24)
            } else {
                continue;
            };
            if zip[name_at..].starts_with(name) {
                zip[size_at..size_at + 4].copy_from_slice(&size.to_le_bytes());
                patched += 1;
            }
        }
        assert_eq!(patched, 2);
    }

    /// Entry sizes in zip headers are not trusted for allocation.
    #[test]
    fn lying_zip_headers_do_not_reserve_memory() {
        let mut zip = archive(&tensor_program(0, &[2, 3], &[3, 1]), &storage()).into_inner();
        lie_about_size(&mut zip, b"w/data.pkl", 0xFFFF_FFF0);
        // Whatever the zip reader makes of it, the result is an error or the
        // real data, never an allocation of the claimed size.
        if let Ok(tensors) = read_archive(std::io::Cursor::new(zip)) {
            assert_eq!(tensors[0].1.shape, [2, 3]);
        }
        assert_eq!(read_limited(&[7u8; 10][..], 10).unwrap(), [7; 10]);
        assert!(error(read_limited(&[7u8; 11][..], 10)).contains("exceeds 10 bytes"));
    }

    /// Repeated memo reads and DUP double an object every few bytes. They
    /// are charged to a copy budget instead of growing without bound.
    #[test]
    fn memo_and_dup_amplification_is_bounded() {
        let mut memo = b"\x80\x02]".to_vec();
        let mut dup = memo.clone();
        for _ in 0..40 {
            memo.extend_from_slice(b"q\x00h\x00\x86");
            dup.extend_from_slice(b"2\x86");
        }
        memo.push(b'.');
        dup.push(b'.');
        let started = std::time::Instant::now();
        assert!(error(Machine::run(&memo)).contains("copies too much"));
        assert!(error(Machine::run(&dup)).contains("copies too much"));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        // Ordinary memo traffic stays well inside the budget.
        assert!(Machine::run(b"\x80\x02]q\x00h\x00h\x00\x87.").is_ok());
    }

    /// Deeply nested containers fail at [`MAX_DEPTH`], so neither parsing,
    /// flattening nor dropping recurses deeply, even on a small stack.
    #[test]
    fn deep_nesting_is_refused_on_a_small_stack() {
        let worker = std::thread::Builder::new().stack_size(256 * 1024).spawn(|| {
            let nested = |levels: usize, wrap: &[u8]| {
                let mut p = b"\x80\x02)".to_vec();
                for _ in 0..levels {
                    p.extend_from_slice(wrap);
                }
                p.push(b'.');
                p
            };
            // `()` is one level deep; 63 more tuples reach the limit.
            assert_eq!(Machine::run(&nested(MAX_DEPTH - 1, b"\x85")).unwrap().depth(), MAX_DEPTH);
            assert!(error(Machine::run(&nested(MAX_DEPTH, b"\x85"))).contains("nested more than 64"));
            assert!(error(Machine::run(&nested(1_000_000, b"\x85"))).contains("nested more than"));
            let mut marked = b"\x80\x02".to_vec();
            marked.extend(std::iter::repeat_n(b'(', 1_000_000));
            marked.push(b')');
            marked.extend(std::iter::repeat_n(b't', 1_000_000));
            marked.push(b'.');
            assert!(error(Machine::run(&marked)).contains("nested more than"));
            // Lists appended into lists, and dictionaries set into dictionaries.
            let mut lists = b"\x80\x02".to_vec();
            lists.extend(std::iter::repeat_n(b']', 1_000_000));
            lists.extend(std::iter::repeat_n(b'a', 999_999));
            lists.push(b'.');
            assert!(error(Machine::run(&lists)).contains("nested more than"));
            let mut dicts = b"\x80\x02".to_vec();
            for _ in 0..200_000 {
                dicts.extend_from_slice(b"}K\x01");
            }
            dicts.extend_from_slice(b"}");
            dicts.extend(std::iter::repeat_n(b's', 200_000));
            dicts.push(b'.');
            assert!(error(Machine::run(&dicts)).contains("nested more than"));
            // A deep but legal dictionary flattens on the small stack.
            let mut legal = b"\x80\x02".to_vec();
            for _ in 0..MAX_DEPTH - 1 {
                legal.extend_from_slice(b"}X\x01\x00\x00\x00k");
            }
            legal.extend_from_slice(b"K\x01");
            legal.extend(std::iter::repeat_n(b's', MAX_DEPTH - 1));
            legal.push(b'.');
            let mut views = Vec::new();
            flatten("", Machine::run(&legal).unwrap(), &mut views).unwrap();
            assert!(views.is_empty());
        });
        worker.unwrap().join().unwrap();
    }

    #[test]
    fn reads_contiguous_and_strided_tensors() {
        let tensors =
            read_archive(archive(&program("torch._utils\n_rebuild_tensor_v2", 0, (2, 3), (3, 1)), &storage())).unwrap();
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].0, "w");
        assert_eq!(tensors[0].1.shape, [2, 3]);
        assert_eq!(tensors[0].1.to_f32().unwrap(), [0., 1., 2., 3., 4., 5.]);
        // The transpose of a 3×2 matrix, read through its strides.
        let tensors =
            read_archive(archive(&program("torch._utils\n_rebuild_tensor_v2", 0, (2, 3), (1, 2)), &storage())).unwrap();
        assert_eq!(tensors[0].1.to_f32().unwrap(), [0., 2., 4., 1., 3., 5.]);
        let tensors =
            read_archive(archive(&program("torch._utils\n_rebuild_tensor_v2", 2, (2, 2), (2, 1)), &storage())).unwrap();
        assert_eq!(tensors[0].1.to_f32().unwrap(), [2., 3., 4., 5.]);
    }

    #[test]
    fn refuses_arbitrary_globals_and_bad_bounds() {
        let evil = read_archive(archive(&program("os\nsystem", 0, (2, 3), (3, 1)), &storage()));
        assert!(evil.unwrap_err().to_string().contains("refusing to load global os.system"));
        let outside =
            read_archive(archive(&program("torch._utils\n_rebuild_tensor_v2", 1, (2, 3), (3, 1)), &storage()));
        assert!(outside.unwrap_err().to_string().contains("out of bounds"));
        assert!(Machine::run(b"\x80\x02cbuiltins\neval\n.").is_err());
        assert!(Machine::run(b"\x80\x02(t").is_err(), "truncated programs fail");
        assert!(read_archive(std::io::Cursor::new(b"not a zip".to_vec())).is_err());
    }

    #[test]
    fn converts_half_precision() {
        let tensor = Tensor {
            dtype: Dtype::BF16,
            shape: vec![2],
            data: [half::bf16::from_f32(1.5), half::bf16::from_f32(-2.0)]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        };
        assert_eq!(tensor.to_f32().unwrap(), [1.5, -2.0]);
        let ints = Tensor { dtype: Dtype::I64, shape: vec![1], data: vec![0; 8] };
        assert!(ints.to_f32().is_err());
    }
}
