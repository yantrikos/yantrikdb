//! The relation registry: the engine's small, pluggable ontology.
//!
//! One place answers "is this relation single-valued?" for both conflict
//! detectors:
//!
//! - the **claims layer** ([`crate::conflict::scan_claim_conflicts`]) fires
//!   only on relations whose `cardinality` is `single`;
//! - the **text layer** (the redundancy trigger's substitution check in
//!   `cognition/triggers.rs`) reads the same relations' `aliases` as text cues,
//!   so a substitution between two memory texts can be tied to the relation it
//!   is the object of ("lives in Denver" → "moved to Austin"), instead of firing
//!   on any two category tokens ("we use Python" / "we also use Rust").
//!
//! # Built-in default
//!
//! [`relations.default.json`](./relations.default.json) ships inside the
//! engine. Its relation names are exactly the functional set the claims layer
//! used before the registry existed, so with nothing plugged the claims layer
//! behaves identically.
//!
//! # Plugging more relations
//!
//! [`crate::YantrikDB::load_relation_registry`] (a file path) and
//! [`crate::YantrikDB::load_relation_registry_json`] (a string) merge a registry
//! document over the current one. A later definition of the same `name`
//! replaces the earlier one; everything else is kept. The registry lives on the
//! engine instance and is not persisted: a host loads its domain files on open.
//!
//! Packs were considered and not used: a pack is a read-only bundle of
//! memories mounted for recall, while conflict detection runs over the host
//! store; a pack can still carry a registry file for its host to load.
//!
//! # Format (JSON)
//!
//! ```json
//! {
//!   "version": 1,
//!   "relations": [
//!     {"name": "lives_in", "cardinality": "single",
//!      "aliases": ["lives in", "moved to"],
//!      "change_cues": ["moved to"],
//!      "inverse": null, "transitive": false,
//!      "maps_to": ["schema:homeLocation"]}
//!   ],
//!   "categories": [
//!     {"name": "programming_languages", "mode": "relational"}
//!   ]
//! }
//! ```
//!
//! Relation fields:
//!
//! - `name` (required) — the relation type, as claims store it.
//! - `cardinality` (required) — `single` (one value at a time: two distinct
//!   values conflict) or `multi` (distinct values are distinct facts).
//! - `aliases` — lowercase text cues whose next word is the relation's object.
//!   Only `single` relations' aliases are used as cues.
//! - `change_cues` — the subset of wording that announces a change ("moved
//!   to"). Reported in the conflict reason; it does not gate detection.
//! - `inverse`, `transitive`, `maps_to` — parsed and stored, not yet used for
//!   inference.
//!
//! Category fields (substitution categories, `substitution_categories.name`):
//!
//! - `exclusive` — today's behaviour: any two member tokens that differ between
//!   two similar texts conflict.
//! - `relational` — the two tokens conflict only when each is the object of
//!   the same single-valued relation cue, with compatible subjects.
//! - `multi` — never conflicts.
//!
//! **Unknown means today's behaviour.** A relation no registry defines is
//! multi-valued (the claims layer's default); a category no registry names
//! keeps the mode stored in the database.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use crate::error::{Result, YantrikDbError};

/// The built-in registry document.
pub const DEFAULT_REGISTRY_JSON: &str = include_str!("relations.default.json");

/// Value cardinality of a relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Cardinality {
    Single,
    Multi,
}

/// How a substitution category's tokens may conflict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CategoryMode {
    /// Any differing member tokens conflict (the stored `exclusive` mode).
    Exclusive,
    /// Member tokens conflict only as objects of the same single-valued relation.
    Relational,
    /// Member tokens never conflict.
    Multi,
}

impl CategoryMode {
    /// The lowercase name, as in the registry JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            CategoryMode::Exclusive => "exclusive",
            CategoryMode::Relational => "relational",
            CategoryMode::Multi => "multi",
        }
    }
}

/// Where a category's effective mode comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeSource {
    /// The relation registry names the category; its mode wins.
    Registry,
    /// The registry does not name it; the stored `conflict_mode` decides.
    Stored,
}

impl ModeSource {
    pub fn as_str(self) -> &'static str {
        match self {
            ModeSource::Registry => "registry",
            ModeSource::Stored => "stored",
        }
    }
}

/// The mode `think()` applies to a substitution category, and its source.
///
/// The single rule for both the conflict scan and `substitution_categories()`,
/// so a listing can never disagree with what runs (#312: the stored column
/// said `exclusive` while the registry applied `relational`). When the
/// registry names the category, its mode wins. Otherwise only a stored
/// `exclusive` conflicts; any other stored value never does, which is
/// reported as `Multi`.
pub fn effective_category_mode(
    registry: &RelationRegistry,
    category: &str,
    stored: &str,
) -> (CategoryMode, ModeSource) {
    match registry.category_mode(category) {
        Some(m) => (m, ModeSource::Registry),
        None if stored == "exclusive" => (CategoryMode::Exclusive, ModeSource::Stored),
        None => (CategoryMode::Multi, ModeSource::Stored),
    }
}

/// One relation definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationDef {
    pub name: String,
    pub cardinality: Cardinality,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub change_cues: Vec<String>,
    #[serde(default)]
    pub inverse: Option<String>,
    #[serde(default)]
    pub transitive: bool,
    #[serde(default)]
    pub maps_to: Vec<String>,
}

/// One category override.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryDef {
    pub name: String,
    pub mode: CategoryMode,
}

/// A registry document as written on disk.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegistryDocument {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub relations: Vec<RelationDef>,
    #[serde(default)]
    pub categories: Vec<CategoryDef>,
}

fn default_version() -> u32 {
    1
}

/// Who a relation cue is about, as far as the words before it tell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CueSubject {
    /// First person: I, we, my, our.
    SelfRef,
    /// A third-person pronoun ("it", "she"): cannot be resolved here.
    Pronoun,
    /// A proper name — capitalised in the text ("Rachel", "CT128").
    Named(String),
    /// A common noun ("the restaurant", "my land"): names a kind, not one
    /// thing, so two of them are not known to be the same subject.
    Common(String),
    /// Nothing before the cue (a fragment such as "Moved to Austin.").
    Unknown,
}

impl CueSubject {
    /// Are two cues known to be about the same subject?
    ///
    /// Strict on purpose. Measured on LongMemEval-S (no LLM), a lenient rule
    /// (pronouns, common nouns and fragments match anything) produced 34
    /// relation flags in 92 stores and all 34 were false — two hotels
    /// "located in" different districts, "it is located in", "the student
    /// runs the course". Only the speaker and a repeated proper name are
    /// known referents.
    pub fn compatible(&self, other: &CueSubject) -> bool {
        use CueSubject::*;
        match (self, other) {
            (SelfRef, SelfRef) => true,
            (Named(a), Named(b)) => a == b,
            _ => false,
        }
    }
}

/// A single-valued relation cue found in a text, with its object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationHit {
    pub relation: String,
    pub subject: CueSubject,
    /// The object word, normalised like substitution tokens.
    pub object: String,
    /// The object looks like a value, not a description: it carries a digit
    /// ("0.28", "25:50") or is capitalised in the text ("Austin"). Adjectives
    /// after a cue ("located in rural ...", "live in small towns") are not.
    pub object_is_value: bool,
    /// The cue is one of the relation's `change_cues`.
    pub change_cue: bool,
}

/// The merged registry used by the engine.
#[derive(Debug, Clone, Default)]
pub struct RelationRegistry {
    relations: HashMap<String, RelationDef>,
    categories: HashMap<String, CategoryMode>,
    /// Cue word sequences of single-valued relations, longest first:
    /// (words, relation, is_change_cue).
    cues: Vec<(Vec<String>, String, bool)>,
    /// First word of every cue, to skip positions cheaply.
    cue_heads: HashSet<String>,
}

/// Words skipped between a subject and its cue ("I have just moved to").
const SUBJECT_FILLER: &[&str] = &[
    "have",
    "has",
    "had",
    "just",
    "recently",
    "now",
    "also",
    "actually",
    "finally",
    "already",
    "still",
    "been",
    "is",
    "am",
    "are",
    "was",
    "were",
    "will",
    "really",
    "officially",
    "only",
    "then",
    "again",
    "currently",
    "eventually",
    "even",
    "since",
];
const SELF_WORDS: &[&str] = &[
    "i", "we", "me", "my", "our", "i've", "i'm", "we've", "we're", "i'd", "i'll", "we'll", "ive",
    "im",
];
const PRONOUN_WORDS: &[&str] = &[
    "he", "she", "they", "it", "his", "her", "their", "its", "he's", "she's", "they've", "they're",
    "it's",
];
/// Words skipped between a cue and its object ("moved to a new place").
const OBJECT_FILLER: &[&str] = &[
    "a", "an", "the", "my", "our", "his", "her", "their", "its", "this", "that", "new", "version",
    "v",
];
/// Words that cannot be an object.
const NON_OBJECTS: &[&str] = &[
    "it", "there", "here", "them", "him", "her", "me", "us", "you", "this", "that", "be", "do",
    "and", "or", "to", "of", "in", "on", "at", "for", "with", "some", "any", "what", "which",
    "how", "if", "a", "an", "the", "be", "is", "was", "not", "so", "too", "very", "also", "now",
    "can", "could", "will", "would", "should", "may", "might", "must",
];

/// Normalise one whitespace-separated word the way substitution tokens are
/// stored (`tokenize_words` in triggers): trim non-alphanumerics, lowercase.
/// Curly apostrophes become straight ones so "I’ve" and "I've" match.
pub fn normalize_word(w: &str) -> String {
    trim_word(w).to_lowercase()
}

/// [`normalize_word`] without the lowercasing.
fn trim_word(w: &str) -> String {
    w.replace('\u{2019}', "'")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_string()
}

/// Positional word list of a text, normalised; empty words dropped.
pub fn positional_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect()
}

impl RelationRegistry {
    /// An empty registry: nothing is single-valued, no category overrides.
    pub fn empty() -> Self {
        Self::default()
    }

    /// The built-in default registry.
    pub fn builtin() -> Self {
        let mut r = Self::empty();
        let doc = Self::parse(DEFAULT_REGISTRY_JSON).expect("built-in relation registry parses");
        r.merge(doc);
        r
    }

    /// Parse a registry document.
    pub fn parse(json: &str) -> Result<RegistryDocument> {
        let doc: RegistryDocument = serde_json::from_str(json).map_err(|e| {
            YantrikDbError::InvalidInput(format!("relation registry is not valid: {e}"))
        })?;
        if doc.version != 1 {
            return Err(YantrikDbError::InvalidInput(format!(
                "relation registry version {} is not supported (expected 1)",
                doc.version
            )));
        }
        for r in &doc.relations {
            if r.name.trim().is_empty() {
                return Err(YantrikDbError::InvalidInput(
                    "relation registry: a relation has an empty name".into(),
                ));
            }
        }
        Ok(doc)
    }

    /// Merge a document over this registry. A later definition with the same
    /// name replaces the earlier one.
    pub fn merge(&mut self, doc: RegistryDocument) {
        for r in doc.relations {
            self.relations.insert(r.name.clone(), r);
        }
        for c in doc.categories {
            self.categories.insert(c.name, c.mode);
        }
        self.rebuild_cues();
    }

    fn rebuild_cues(&mut self) {
        let mut cues: Vec<(Vec<String>, String, bool)> = Vec::new();
        for r in self.relations.values() {
            if r.cardinality != Cardinality::Single {
                continue;
            }
            let change: HashSet<String> = r
                .change_cues
                .iter()
                .map(|c| positional_words(c).join(" "))
                .collect();
            for a in r.aliases.iter().chain(r.change_cues.iter()) {
                let words = positional_words(a);
                if words.is_empty() {
                    continue;
                }
                let is_change = change.contains(&words.join(" "));
                if !cues.iter().any(|(w, n, _)| *w == words && *n == r.name) {
                    cues.push((words, r.name.clone(), is_change));
                }
            }
        }
        // Longest cue first so "has moved to" wins over "moved to"; then by
        // words and name so the order never depends on HashMap iteration.
        cues.sort_by(|a, b| {
            b.0.len()
                .cmp(&a.0.len())
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        self.cue_heads = cues.iter().map(|(w, _, _)| w[0].clone()).collect();
        self.cues = cues;
    }

    /// Is this relation single-valued?
    pub fn is_functional(&self, rel_type: &str) -> bool {
        self.relations
            .get(rel_type)
            .is_some_and(|r| r.cardinality == Cardinality::Single)
    }

    /// All single-valued relation names, sorted.
    pub fn functional_relations(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .relations
            .values()
            .filter(|r| r.cardinality == Cardinality::Single)
            .map(|r| r.name.clone())
            .collect();
        v.sort();
        v
    }

    /// The single-valued relation names as a SQL literal list for `IN (...)`.
    /// Names can come from a plugged data file, so each is quoted as a SQL
    /// string literal (single quotes doubled).
    pub fn functional_sql_list(&self) -> String {
        self.functional_relations()
            .iter()
            .map(|r| format!("'{}'", r.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// A relation's definition, if any registry defines it.
    pub fn relation(&self, name: &str) -> Option<&RelationDef> {
        self.relations.get(name)
    }

    /// The registry's mode for a category, if it names one. `None` means the
    /// stored mode applies.
    pub fn category_mode(&self, category: &str) -> Option<CategoryMode> {
        self.categories.get(category).copied()
    }

    /// Single-valued relation cues in `text`, with their objects.
    pub fn relation_hits(&self, text: &str) -> Vec<RelationHit> {
        if self.cues.is_empty() {
            return Vec::new();
        }
        // Original-case words, index-aligned with `words`, for the
        // proper-name and value tests.
        // `ends_clause[k]`: word k is followed by clause punctuation, so no
        // object can sit after it ("the world we live in. Now, ...").
        let (raw, ends_clause): (Vec<String>, Vec<bool>) = text
            .split_whitespace()
            .filter_map(|w| {
                let t = trim_word(w);
                if t.is_empty() {
                    return None;
                }
                let tail = w.trim_end_matches(['"', '\'', ')', ']', '*']);
                Some((t, tail.ends_with(['.', ',', ';', ':', '!', '?'])))
            })
            .unzip();
        let words: Vec<String> = raw.iter().map(|w| w.to_lowercase()).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < words.len() {
            if !self.cue_heads.contains(&words[i]) {
                i += 1;
                continue;
            }
            let Some((cue, rel, change)) = self
                .cues
                .iter()
                .find(|(w, _, _)| words.len() >= i + w.len() && words[i..i + w.len()] == w[..])
            else {
                i += 1;
                continue;
            };
            let mut j = i + cue.len();
            while j < words.len() && OBJECT_FILLER.contains(&words[j].as_str()) {
                j += 1;
            }
            if ends_clause[i..j].iter().any(|e| *e) {
                i += cue.len();
                continue;
            }
            if let Some(obj) = words.get(j) {
                if !NON_OBJECTS.contains(&obj.as_str()) {
                    let r = &raw[j];
                    out.push(RelationHit {
                        relation: rel.clone(),
                        subject: subject_before(&words, &raw, i),
                        object: obj.clone(),
                        object_is_value: r.chars().any(|c| c.is_ascii_digit())
                            || r.chars().next().is_some_and(|c| c.is_uppercase()),
                        change_cue: *change,
                    });
                }
            }
            i += cue.len();
        }
        out
    }
}

/// The subject word before position `cue_start`, skipping auxiliaries.
fn subject_before(words: &[String], raw: &[String], cue_start: usize) -> CueSubject {
    let mut k = cue_start;
    while k > 0 {
        k -= 1;
        let w = words[k].as_str();
        let stem = w.split('\'').next().unwrap_or(w);
        if SUBJECT_FILLER.contains(&w) || SUBJECT_FILLER.contains(&stem) {
            continue;
        }
        if SELF_WORDS.contains(&w) || SELF_WORDS.contains(&stem) {
            return CueSubject::SelfRef;
        }
        if PRONOUN_WORDS.contains(&w) || PRONOUN_WORDS.contains(&stem) {
            return CueSubject::Pronoun;
        }
        if raw[k].chars().next().is_some_and(|c| c.is_uppercase()) {
            return CueSubject::Named(w.to_string());
        }
        return CueSubject::Common(w.to_string());
    }
    CueSubject::Unknown
}

/// Two texts' conflicting single-valued relation hits: the first pair of
/// hits on the same relation with compatible subjects and distinct objects.
/// Deterministic: hits are compared in text order.
pub fn conflicting_hits<'a>(
    a: &'a [RelationHit],
    b: &'a [RelationHit],
) -> Option<(&'a RelationHit, &'a RelationHit)> {
    for ha in a {
        for hb in b {
            if ha.relation == hb.relation
                && ha.object_is_value
                && hb.object_is_value
                && ha.object != hb.object
                && ha.subject.compatible(&hb.subject)
                // The same text may state both values ("moved from Denver to
                // Austin"); a value present in both texts is not a change.
                && !a.iter().any(|x| x.relation == hb.relation && x.object == hb.object)
                && !b.iter().any(|x| x.relation == ha.relation && x.object == ha.object)
            {
                return Some((ha, hb));
            }
        }
    }
    None
}

static BUILTIN: OnceLock<Arc<RelationRegistry>> = OnceLock::new();

/// The shared built-in registry (parsed once per process).
pub fn builtin_registry() -> Arc<RelationRegistry> {
    BUILTIN
        .get_or_init(|| Arc::new(RelationRegistry::builtin()))
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The functional set the claims layer used before the registry existed.
    /// The built-in default must keep exactly these, or the claims layer's
    /// behaviour changes.
    const LEGACY_FUNCTIONAL_REL_TYPES: &[&str] = &[
        "is",
        "runs",
        "runs_version",
        "is_at_version",
        "version_of",
        "schema_version",
        "pinned_to",
        "pin_range",
        "located_at",
        "located_in",
        "based_in",
        "lives_in",
        "hometown",
        "born_in",
        "headquartered_in",
        "current_state",
        "deployed_state",
        "released_state",
        "ceo_of",
        "cto_of",
        "cfo_of",
        "married_to",
        "spouse",
        "subsidiary_of",
        "birthday",
        "age",
        "email",
        "phone",
        "full_name",
    ];

    #[test]
    fn builtin_functional_set_equals_the_legacy_list() {
        let reg = RelationRegistry::builtin();
        let mut legacy: Vec<String> = LEGACY_FUNCTIONAL_REL_TYPES
            .iter()
            .map(|s| s.to_string())
            .collect();
        legacy.sort();
        assert_eq!(reg.functional_relations(), legacy);
        for r in ["works_at", "created", "leads", "likes", "uses"] {
            assert!(!reg.is_functional(r), "{r} must stay multi-valued");
        }
    }

    /// The seeded substitution categories are many-valued in general (teams
    /// use several languages, clouds, databases; "data", "platform" and
    /// "mobile" are ordinary words), so the default makes them `relational`.
    /// Learned categories are not named and keep their stored mode.
    #[test]
    fn builtin_makes_seeded_categories_relational() {
        let reg = RelationRegistry::builtin();
        for c in [
            "databases",
            "cloud_providers",
            "programming_languages",
            "frameworks",
            "roles",
            "infrastructure",
            "editors_tools",
            "llm_providers",
        ] {
            assert_eq!(reg.category_mode(c), Some(CategoryMode::Relational), "{c}");
        }
        assert_eq!(reg.category_mode("learned_anything"), None);
    }

    #[test]
    fn plugged_document_adds_and_overrides() {
        let mut reg = RelationRegistry::builtin();
        reg.merge(
            RelationRegistry::parse(
                r#"{"relations":[
                    {"name":"works_at","cardinality":"single","aliases":["works at"],
                     "inverse":"employs","transitive":false,"maps_to":["schema:worksFor"]},
                    {"name":"email","cardinality":"multi"}],
                   "categories":[{"name":"roles","mode":"multi"}]}"#,
            )
            .unwrap(),
        );
        assert!(reg.is_functional("works_at"));
        assert!(!reg.is_functional("email"), "later definition replaces");
        assert!(reg.is_functional("lives_in"), "untouched entries are kept");
        assert_eq!(reg.category_mode("roles"), Some(CategoryMode::Multi));
        assert_eq!(reg.category_mode("colour"), None, "unknown keeps stored");
        let w = reg.relation("works_at").unwrap();
        assert_eq!(w.inverse.as_deref(), Some("employs"));
        assert_eq!(w.maps_to, vec!["schema:worksFor".to_string()]);
    }

    #[test]
    fn bad_documents_are_refused() {
        assert!(RelationRegistry::parse("{").is_err());
        assert!(RelationRegistry::parse(r#"{"version":2}"#).is_err());
        assert!(
            RelationRegistry::parse(r#"{"relations":[{"name":"x","cardinality":"some"}]}"#)
                .is_err()
        );
        assert!(
            RelationRegistry::parse(r#"{"relations":[{"name":" ","cardinality":"single"}]}"#)
                .is_err()
        );
    }

    #[test]
    fn hits_carry_relation_subject_object() {
        let reg = RelationRegistry::builtin();
        let h = reg.relation_hits("I just moved to Austin last week.");
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].relation, "lives_in");
        assert_eq!(h[0].subject, CueSubject::SelfRef);
        assert_eq!(h[0].object, "austin");
        assert!(h[0].change_cue);

        let h = reg.relation_hits("Pranab lives in Denver");
        assert_eq!(h[0].subject, CueSubject::Named("pranab".into()));
        assert_eq!(h[0].object, "denver");
        assert!(!h[0].change_cue);

        let h = reg.relation_hits("CT128 runs 0.27 today");
        assert_eq!(h[0].relation, "runs");
        assert_eq!(h[0].object, "0.27");

        assert!(reg.relation_hits("We use Python").is_empty());
        assert!(reg.relation_hits("we also use Rust").is_empty());
    }

    #[test]
    fn conflicting_hits_need_same_relation_and_compatible_subjects() {
        let reg = RelationRegistry::builtin();
        let a = reg.relation_hits("I live in Denver");
        let b = reg.relation_hits("I moved to Austin");
        assert!(conflicting_hits(&a, &b).is_some());

        let c = reg.relation_hits("My sister lives in Boston");
        assert!(
            conflicting_hits(&a, &c).is_none(),
            "the speaker and the sister are different subjects"
        );

        let d = reg.relation_hits("I live in Denver, near the park");
        assert!(conflicting_hits(&a, &d).is_none(), "same value");

        // Unresolvable subjects never match: a pronoun, a common noun.
        let it_a = reg.relation_hits("It is located in Midtown, near the park");
        let it_b = reg.relation_hits("It is located in SoHo, near the park");
        assert!(conflicting_hits(&it_a, &it_b).is_none(), "pronoun subject");
        let ho_a = reg.relation_hits("The hotel is located in Midtown");
        let ho_b = reg.relation_hits("The hotel is located in SoHo");
        assert!(
            conflicting_hits(&ho_a, &ho_b).is_none(),
            "common-noun subject"
        );
        let nm_a = reg.relation_hits("The Jane Hotel is located in Midtown");
        let nm_b = reg.relation_hits("The Jane Hotel is located in SoHo");
        assert!(
            conflicting_hits(&nm_a, &nm_b).is_some(),
            "repeated proper name"
        );

        // An object never sits across clause punctuation.
        let cl = reg.relation_hits("the world we live in. Now, about books");
        assert!(cl.is_empty(), "{cl:?}");
        let cl2 = reg.relation_hits("the place I live in, Denver mostly");
        assert!(cl2.is_empty(), "{cl2:?}");

        // A description after the cue is not a value.
        let adj = reg.relation_hits("I live in small towns mostly");
        assert!(!adj[0].object_is_value);
        assert!(conflicting_hits(&a, &adj).is_none(), "adjective object");

        let e = reg.relation_hits("I moved from Denver to Austin");
        let f = reg.relation_hits("I moved to Austin");
        assert!(conflicting_hits(&e, &f).is_none());
    }
}
