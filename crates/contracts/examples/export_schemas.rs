use std::{env, fs, io, path::PathBuf};

fn main() -> io::Result<()> {
    let destination = env::args_os().nth(1).map(PathBuf::from).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "provide the schema destination directory",
        )
    })?;
    fs::create_dir_all(&destination)?;
    let documents = match env::args().nth(2).as_deref() {
        None => resut_contracts::schema::documents(),
        Some("2") => vec![resut_contracts::schema::evidence_v2()],
        Some(_) => {
            return Err(io::Error::other(
                "expected schema revision 2 or no revision",
            ));
        }
    };
    for (name, schema) in documents {
        let json = serde_json::to_string_pretty(&schema)?;
        fs::write(
            destination.join(format!("{name}.schema.json")),
            format!("{json}\n"),
        )?;
    }
    Ok(())
}
