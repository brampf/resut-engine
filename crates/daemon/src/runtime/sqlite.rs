//! Small binding to the macOS SQLite library. The database is exclusively
//! owned by the daemon and all access is serialized by the runtime mutex.
use std::{
    ffi::{CStr, CString},
    io,
    os::{
        raw::{c_char, c_int, c_void},
        unix::ffi::OsStrExt,
    },
    path::Path,
    ptr::{self, NonNull},
};

#[repr(C)]
struct Connection {
    _private: [u8; 0],
}

type RowCallback =
    unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int;

#[link(name = "sqlite3")]
unsafe extern "C" {
    fn sqlite3_open_v2(
        path: *const c_char,
        db: *mut *mut Connection,
        flags: c_int,
        vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close(db: *mut Connection) -> c_int;
    fn sqlite3_exec(
        db: *mut Connection,
        sql: *const c_char,
        callback: Option<RowCallback>,
        context: *mut c_void,
        message: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_errmsg(db: *mut Connection) -> *const c_char;
}

pub(super) struct Db(NonNull<Connection>);

// The default macOS SQLite build supports moving a connection between threads.
// Db has exclusive ownership, is not Sync, and the mutex serializes calls.
unsafe impl Send for Db {}

impl Db {
    pub fn open(path: &Path) -> io::Result<Self> {
        let path = CString::new(path.as_os_str().as_bytes())?;
        let mut connection = ptr::null_mut();
        // SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX | SQLITE_OPEN_NOFOLLOW.
        // The file is created separately with exclusive private permissions.
        let status =
            unsafe { sqlite3_open_v2(path.as_ptr(), &mut connection, 0x0101_0002, ptr::null()) };
        let db = Self(
            NonNull::new(connection)
                .ok_or_else(|| io::Error::other("SQLite failed to allocate a connection"))?,
        );
        if status != 0 {
            return Err(db.error());
        }
        Ok(db)
    }

    fn error(&self) -> io::Error {
        // SQLite owns a NUL-terminated error string valid until the next call.
        let text = unsafe { CStr::from_ptr(sqlite3_errmsg(self.0.as_ptr())) }.to_string_lossy();
        io::Error::other(format!("job index: {text}"))
    }

    pub fn exec(&self, sql: &str) -> io::Result<()> {
        self.run(sql, None, ptr::null_mut())
    }

    pub fn query(&self, sql: &str) -> io::Result<Vec<String>> {
        let mut rows = Vec::new();
        self.run(sql, Some(collect), (&mut rows as *mut Vec<String>).cast())?;
        Ok(rows)
    }

    fn run(
        &self,
        sql: &str,
        callback: Option<RowCallback>,
        context: *mut c_void,
    ) -> io::Result<()> {
        let sql = CString::new(sql)?;
        // SQLite runs any callback synchronously and never retains these pointers.
        let status = unsafe {
            sqlite3_exec(
                self.0.as_ptr(),
                sql.as_ptr(),
                callback,
                context,
                ptr::null_mut(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(self.error())
        }
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        // No API in this wrapper leaves prepared statements or callbacks alive.
        unsafe {
            sqlite3_close(self.0.as_ptr());
        }
    }
}

// Queries through this callback select exactly one non-null text or numeric column.
unsafe extern "C" fn collect(
    context: *mut c_void,
    size: c_int,
    values: *mut *mut c_char,
    _: *mut *mut c_char,
) -> c_int {
    if size != 1 {
        return 1;
    }
    // SQLite provides the array and string for the duration of this call.
    let value = unsafe { *values };
    if value.is_null() {
        return 1;
    }
    let Ok(value) = (unsafe { CStr::from_ptr(value) }).to_str() else {
        return 1;
    };
    // query supplies a unique live Vec for the duration of sqlite3_exec.
    unsafe { &mut *context.cast::<Vec<String>>() }.push(value.to_owned());
    0
}

pub(super) fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}
