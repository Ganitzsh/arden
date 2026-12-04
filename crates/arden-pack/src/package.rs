//! The check of a package's required files: the files the title pack names
//! (`[[package.required]]`) that the title stops without, looked for in the package
//! folder before a start, so that a missing one is named instead of the title stopping
//! later with nothing saying why.

/// What is wrong with a package's required files (the title pack's
/// `[[package.required]]`): those not there, and those of another size than
/// in a copy that runs (`(file, size)`).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PackageCheck<'a> {
    pub missing: Vec<&'a crate::RequiredFile>,
    pub other_size: Vec<(&'a crate::RequiredFile, u64)>,
}

/// Checks the pack's required files in the package folder `dir`.
pub fn check_package<'a>(pack: &'a crate::Pack, dir: &std::path::Path) -> PackageCheck<'a> {
    let mut check = PackageCheck::default();
    for file in &pack.package.required {
        let path = file
            .path
            .split('/')
            .fold(dir.to_path_buf(), |p, part| p.join(part));
        match std::fs::metadata(&path) {
            Ok(m) if m.is_file() && m.len() == file.size => {}
            Ok(m) if m.is_file() => check.other_size.push((file, m.len())),
            _ => check.missing.push(file),
        }
    }
    check
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pack of our own, with required files of made-up names and sizes.
    fn pack() -> crate::Pack {
        let text = format!(
            "[pack]\nformat = 1\nlabel = \"test\"\nbuilds = [\"{}\"]\n\
             [[package.required]]\npath = \"data/one.bin\"\nsize = 64\nwithout = \"it stops\"\n\
             [[package.required]]\npath = \"two.bin\"\nsize = 8\nwithout = \"it stops too\"\n",
            "0".repeat(64)
        );
        crate::Pack::parse(&text, std::path::Path::new("test.toml")).unwrap()
    }

    /// A package folder of our own making, with the pack's required files
    /// at the given sizes (`None`: left out).
    fn package(name: &str, pack: &crate::Pack, sizes: &[Option<u64>]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("arden-pack-package-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (file, size) in pack.package.required.iter().zip(sizes) {
            if let Some(size) = size {
                let path = file
                    .path
                    .split('/')
                    .fold(dir.clone(), |p, part| p.join(part));
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::File::create(&path)
                    .unwrap()
                    .set_len(*size)
                    .unwrap();
            }
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_complete_package_passes() {
        let pack = pack();
        let sizes: Vec<_> = pack.package.required.iter().map(|f| Some(f.size)).collect();
        let dir = package("complete", &pack, &sizes);
        assert_eq!(check_package(&pack, &dir), PackageCheck::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_or_resized_file_is_named() {
        let pack = pack();
        let required = &pack.package.required;
        let dir = package("missing", &pack, &[None, None]);
        let check = check_package(&pack, &dir);
        assert_eq!(check.missing.len(), required.len());
        assert!(check.other_size.is_empty());
        let _ = std::fs::remove_dir_all(&dir);

        let short: Vec<_> = required.iter().map(|f| Some(f.size / 2)).collect();
        let dir = package("short", &pack, &short);
        let check = check_package(&pack, &dir);
        assert!(check.missing.is_empty());
        assert_eq!(
            check
                .other_size
                .iter()
                .map(|(f, n)| (f.path.as_str(), *n))
                .collect::<Vec<_>>(),
            required
                .iter()
                .map(|f| (f.path.as_str(), f.size / 2))
                .collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
