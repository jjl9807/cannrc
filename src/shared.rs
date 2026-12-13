//! Thread-safe clients of the single-threaded CANN runtime.

use crate::{Buffer, Device, Error, Result, Runtime};
#[cfg(feature = "aclnn")]
use crate::{TensorLayout, ops::BinaryOp};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

struct Worker {
    sender: Sender<Command>,
    thread: JoinHandle<()>,
}

enum Command {
    Open(u32, Sender<Result<()>>),
    Release(Sender<()>),
    Free(u64),
    Run(Box<dyn FnOnce(&mut Session<'_>) + Send>),
    Shutdown,
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> i32;
}

extern "C" fn shutdown() {
    let worker = WORKER.lock().unwrap_or_else(|err| err.into_inner()).take();
    if let Some(worker) = worker {
        let _ = worker.sender.send(Command::Shutdown);
        if worker.thread.thread().id() != thread::current().id() {
            let _ = worker.thread.join();
        }
    }
}

impl Worker {
    fn sender() -> Result<Sender<Command>> {
        let mut worker = WORKER.lock().map_err(|_| Error::WorkerUnavailable)?;
        if let Some(worker) = worker.as_ref() {
            return Ok(worker.sender.clone());
        }

        let (sender, receiver) = mpsc::channel();
        let (ready, started) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("cannrc".into())
            .spawn(move || {
                let mut runtime = match Runtime::init() {
                    Ok(runtime) => runtime,
                    Err(err) => {
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                // Register after aclInit so the worker can finalize CANN before its libraries unload.
                if unsafe { atexit(shutdown) } != 0 {
                    let _ = ready.send(Err(Error::WorkerUnavailable));
                    return;
                }
                let _ = ready.send(Ok(()));
                Self::serve(&mut runtime, receiver);
            })
            .map_err(|_| Error::WorkerUnavailable)?;
        started.recv().map_err(|_| Error::WorkerUnavailable)??;
        *worker = Some(Self {
            sender: sender.clone(),
            thread,
        });
        Ok(sender)
    }

    fn serve(runtime: &mut Runtime, receiver: Receiver<Command>) {
        let mut first_device = true;
        while let Ok(Command::Open(ordinal, reply)) = receiver.recv() {
            let device = match runtime.open(ordinal) {
                Ok(device) => device,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    continue;
                }
            };
            // Opening the first device installs additional CANN exit handlers. Run shutdown before them even if a static tensor still owns a buffer. The earlier hook covers processes that never open a valid device.
            if first_device {
                if unsafe { atexit(shutdown) } != 0 {
                    let _ = reply.send(Err(Error::WorkerUnavailable));
                    return;
                }
                first_device = false;
            }
            if reply.send(Ok(())).is_err() {
                continue;
            }
            let mut session = Session {
                device: &device,
                buffers: HashMap::new(),
                next_id: 0,
            };
            // Each successful open owns one lease. Rust clones share that lease until their last drop.
            let mut leases = 1usize;
            let released = loop {
                let Ok(command) = receiver.recv() else { return };
                match command {
                    Command::Open(requested, reply) if requested == ordinal => {
                        let result = device.bind();
                        let usable = result.is_ok();
                        if reply.send(result).is_ok() && usable {
                            leases += 1;
                        }
                    }
                    Command::Open(requested, reply) => {
                        let _ = reply.send(Err(Error::DeviceInUse {
                            active: ordinal,
                            requested,
                        }));
                    }
                    Command::Run(job) => job(&mut session),
                    Command::Free(id) => {
                        session.buffers.remove(&id);
                    }
                    Command::Release(done) => {
                        leases -= 1;
                        if leases == 0 {
                            break done;
                        }
                        let _ = done.send(());
                    }
                    Command::Shutdown => return,
                }
            };
            drop(session);
            let result = device.close();
            let _ = released.send(());
            if let Err(err) = result {
                // A failed teardown must never be followed by a fresh session on this runtime.
                while let Ok(Command::Open(_, reply)) = receiver.recv() {
                    let _ = reply.send(Err(err.clone()));
                }
                return;
            }
        }
    }
}

// Only this thread sees borrowed buffers or CANN handles. Clients refer to allocations by id.
struct Session<'a> {
    device: &'a Device<'a>,
    buffers: HashMap<u64, Buffer<'a>>,
    next_id: u64,
}

impl<'a> Session<'a> {
    fn insert(&mut self, buffer: Buffer<'a>) -> Result<u64> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(Error::SizeOverflow)?;
        self.buffers.insert(id, buffer);
        Ok(id)
    }

    fn get(&self, id: u64) -> Result<&Buffer<'a>> {
        self.buffers.get(&id).ok_or(Error::DeviceMismatch)
    }
}

#[derive(Debug)]
struct Lease {
    ordinal: u32,
    sender: Sender<Command>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Finish the last device reset before the caller can start process teardown.
        let (done, released) = mpsc::channel();
        if self.sender.send(Command::Release(done)).is_ok() {
            let _ = released.recv();
        }
    }
}

/// A clonable handle to one shared context and stream. Calls from different threads are serialized.
#[derive(Debug, Clone)]
pub struct SharedDevice(Arc<Lease>);

impl SharedDevice {
    /// Reuse the active session or open a device on the process-wide CANN thread.
    pub fn open(ordinal: u32) -> Result<Self> {
        let sender = Worker::sender()?;
        let (reply, result) = mpsc::channel();
        sender
            .send(Command::Open(ordinal, reply))
            .map_err(|_| Error::WorkerUnavailable)?;
        result.recv().map_err(|_| Error::WorkerUnavailable)??;
        Ok(Self(Arc::new(Lease { ordinal, sender })))
    }

    pub fn ordinal(&self) -> u32 {
        self.0.ordinal
    }

    fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut Session<'_>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (reply, result) = mpsc::channel();
        self.0
            .sender
            .send(Command::Run(Box::new(move |session| {
                let _ = reply.send(job(session));
            })))
            .map_err(|_| Error::WorkerUnavailable)?;
        result.recv().map_err(|_| Error::WorkerUnavailable)?
    }

    fn allocate(
        &self,
        create: impl for<'a> FnOnce(&Session<'a>) -> Result<Buffer<'a>> + Send + 'static,
    ) -> Result<SharedBuffer> {
        let id = self.run(move |session| {
            let buffer = create(session)?;
            session.insert(buffer)
        })?;
        Ok(SharedBuffer {
            device: self.clone(),
            id,
        })
    }

    pub fn upload(&self, values: Vec<f32>) -> Result<SharedBuffer> {
        self.allocate(move |session| session.device.upload(&values))
    }

    pub fn zeros(&self, len: usize) -> Result<SharedBuffer> {
        self.allocate(move |session| session.device.zeros(len))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.run(|session| session.device.synchronize())
    }
}

/// An owned allocation that keeps its device session alive across threads.
#[derive(Debug)]
pub struct SharedBuffer {
    device: SharedDevice,
    id: u64,
}

#[cfg(feature = "aclnn")]
impl SharedBuffer {
    /// Add two equal-shaped views, including views with zero strides, into new contiguous storage.
    pub fn add(
        &self,
        rhs: &Self,
        lhs_layout: TensorLayout,
        rhs_layout: TensorLayout,
    ) -> Result<Self> {
        self.binary(BinaryOp::Add, rhs, lhs_layout, rhs_layout)
    }

    /// Multiply two F32 matrices using their logical shapes and strides.
    pub fn matmul(
        &self,
        rhs: &Self,
        lhs_layout: TensorLayout,
        rhs_layout: TensorLayout,
    ) -> Result<Self> {
        self.binary(BinaryOp::Matmul, rhs, lhs_layout, rhs_layout)
    }

    fn binary(
        &self,
        op: BinaryOp,
        rhs: &Self,
        lhs_layout: TensorLayout,
        rhs_layout: TensorLayout,
    ) -> Result<Self> {
        if self.device.ordinal() != rhs.device.ordinal() {
            return Err(Error::DeviceMismatch);
        }
        let (lhs, rhs) = (self.id, rhs.id);
        self.device.allocate(move |session| {
            session
                .get(lhs)?
                .binary(op, session.get(rhs)?, &lhs_layout, &rhs_layout)
        })
    }

    /// Apply ReLU to a view and return a new contiguous buffer.
    pub fn relu(&self, layout: TensorLayout) -> Result<Self> {
        let id = self.id;
        self.device
            .allocate(move |session| session.get(id)?.relu(&layout))
    }
}

impl SharedBuffer {
    pub fn zero_range(&mut self, range: std::ops::Range<usize>) -> Result<()> {
        let id = self.id;
        self.device.run(move |session| {
            session
                .buffers
                .get_mut(&id)
                .ok_or(Error::DeviceMismatch)?
                .zero_range(range)
        })
    }

    pub fn try_clone(&self) -> Result<Self> {
        let id = self.id;
        self.device
            .allocate(move |session| session.get(id)?.try_clone())
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let id = self.id;
        self.device.run(move |session| session.get(id)?.to_vec())
    }
}

impl Drop for SharedBuffer {
    fn drop(&mut self) {
        // The release of the last device lease is queued after this removal.
        let _ = self.device.0.sender.send(Command::Free(self.id));
    }
}
