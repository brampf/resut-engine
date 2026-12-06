use std::{env, fs, io, path::PathBuf};

fn main() -> io::Result<()> {
    let destination = env::args_os().nth(1).map(PathBuf::from).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "provide the schema destination directory",
        )
    })?;
    fs::create_dir_all(&destination)?;
    for (name, schema) in resut_contracts::schema::documents() {
        let json = serde_json::to_string_pretty(&schema)?;
        fs::write(
            destination.join(format!("{name}.schema.json")),
            format!("{json}\n"),
        )?;
    }
    Ok(())
}
