//! What the title pack (`arden_pack`, the parent fork's `TITLEPACK.md`) says of the title's shaders
//! and of its resources' places, for the layer's behaviours that follow particular programs of a
//! title: the decoration bake's own pass, the ambient stand-in, the mirror's view, the frame
//! generation camera, the interface composite at native size, a dispatch count.
//!
//! A behaviour names a tag; which programs carry it is the pack's (`[[shader]]` rules, by hash or
//! by a name the container holds), worked out once when a shader is first seen
//! (`pipeline::Shader::tags`). Without a pack no shader has a tag and every such behaviour is off,
//! as for any title nobody has written a pack for.
//!
//! The tags, by behaviour:
//!
//! | tag | behaviour |
//! |---|---|
//! | `count_dispatches` | `draw::defrag_counts`: its dispatches and groups are counted for the memory lines |
//! | `bake_pixel`, `bake_geometry` | a draw of the title's texture bake gets a pass of its own ahead (`draw`) |
//! | `census:<label>` | the walls trace counts its dispatches under `<label>` |
//! | `velocity_a`, `velocity_b` | the two programs of the full-screen velocity pass: frame generation's camera |
//! | `composite_a`, `composite_b` | the two programs of the interface composite: native-size viewport, Streamline's interface |
//! | `ambient:resolve`, `ambient:radiance`, `ambient:air`, `ambient:miss` | the ambient stand-in's programs (`ambient::Role`) |
//! | `mirror:sky`, `mirror:mask` | the mirror's view (`mirror::Part`) |
//!
//! Numbers a behaviour needs of the title's programs (where in a root table a program finds a
//! resource) are the pack's `[values]`, named `<behaviour>.<what>` ([`value`], [`slot`]).

/// The tags of a shader, from the run's pack; empty without one.
pub(crate) fn tags(stage: &str, hash: &str, container: &[u8]) -> Vec<&'static str> {
    arden_pack::active().map_or_else(Vec::new, |p| {
        let mut t: Vec<&'static str> = p.shader_tags(stage, hash, container);
        t.sort_unstable();
        t.dedup();
        t
    })
}

/// A named number of the run's pack (`[values]`).
pub(crate) fn value(name: &str) -> Option<u64> {
    arden_pack::active()?.value(name)
}

/// A place in a program's root signature, `(root parameter, dword in its table)`, from the
/// values `<name>.root` and `<name>.at`.
pub(crate) fn slot(name: &str) -> Option<(u8, u32)> {
    let root = u8::try_from(value(&format!("{name}.root"))?).ok()?;
    let at = u32::try_from(value(&format!("{name}.at"))?).ok()?;
    Some((root, at))
}

/// The labels the pack gives `census:` tags, in its order (for the walls trace).
pub(crate) fn census_labels() -> Vec<&'static str> {
    let Some(p) = arden_pack::active() else {
        return Vec::new();
    };
    let mut out: Vec<&'static str> = Vec::new();
    for rule in &p.shaders {
        for t in &rule.tags {
            if let Some(label) = t.strip_prefix("census:")
                && !out.contains(&label)
            {
                out.push(label);
            }
        }
    }
    out
}
