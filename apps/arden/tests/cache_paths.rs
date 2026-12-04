use std::{fs, process::Command};

#[test]
fn warming_an_empty_folder_uses_the_configured_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let local = tmp.path().join("AppData");
    let home = tmp.path().join("Arden 空 é");
    let input = tmp.path().join("empty");
    fs::create_dir(&input).unwrap();

    let mut warm = Command::new(env!("CARGO_BIN_EXE_arden"));
    warm.current_dir(tmp.path())
        .args(["translate", "--warm", "all"])
        .arg(input)
        .env("LOCALAPPDATA", &local)
        .env("ARDEN_HOME", &home)
        .env_remove("ARDEN_CONFIG")
        .env_remove("ARDEN_CACHE_DIR")
        .env_remove("ARDEN_LOG_FILE");

    let output = warm.output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(home.join("cache/shaders").is_dir());
    assert!(!local.exists());

    let explicit = tmp.path().join("separate cache");
    let output = warm.env("ARDEN_CACHE_DIR", &explicit).output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(explicit.join("shaders").is_dir());
    assert!(!local.exists());
}
