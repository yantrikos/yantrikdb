//! Opt-in, read-only preference for an explicit change of plan. No link is
//! inferred. Inspect only close host matches already admitted by recall.
use super::YantrikDB;
use crate::error::Result;
use crate::types::RecallResult;
use std::collections::HashSet;

const HEAD: usize = 8;
const TAG: &str = "plan_update";

pub(super) fn tagged(row: &RecallResult) -> bool {
    row.why_retrieved.iter().any(|w| w == TAG)
}

// Require an explicit present-day request and a multiword named subject.
// "What was the original plan?" and bare "it" never opt into this rule.
fn subject(query: &str) -> Option<String> {
    if query.len() > 256 {
        return None;
    }
    let q = query.trim().trim_end_matches('?').to_ascii_lowercase();
    let words: Vec<_> = q.split_whitespace().collect();
    let topic = match words.as_slice() {
        ["what", "is", "the", rest @ ..] | ["what's", "the", rest @ ..] => match rest {
            ["current" | "latest", "plan", "for", topic @ ..]
            | ["current" | "latest", "status", "of", topic @ ..] => topic,
            _ => return None,
        },
        ["is", topic @ .., "still", "on"] | ["when" | "where", "is", topic @ .., "now"] => topic,
        _ => return None,
    };
    let topic = match topic {
        ["the" | "our" | "my", rest @ ..] => rest,
        _ => topic,
    };
    if !(2..=6).contains(&topic.len())
        || topic.iter().any(|w| {
            !w.chars().all(|c| c.is_alphanumeric() || c == '-')
                || matches!(
                    *w,
                    "and" | "or" | "original" | "previous" | "before" | "last" | "old"
                )
        })
    {
        return None;
    }
    Some(topic.join(" "))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Evidence {
    Plan,
    Change,
    Artifact,
    Other,
}

// A report about a deck or agenda is not a change to the event itself.
// Match complete clauses. Reject questions, quoted speech and qualifications.
fn evidence(text: &str, topic: &str) -> Evidence {
    use Evidence::*;
    if text.len() > 256 {
        return Other;
    }
    let s = text
        .trim()
        .trim_end_matches(['.', '!'])
        .to_ascii_lowercase();
    if s.strip_prefix("the ")
        .unwrap_or(&s)
        .strip_prefix(topic)
        .is_some_and(|suffix| {
            [
                " agenda ", " notes ", " slides ", " menu ", " report ", " deck ",
            ]
            .iter()
            .any(|part| suffix.starts_with(part))
        })
    {
        return Artifact;
    }
    let (correction, s) = s
        .strip_prefix("correction: ")
        .map_or((false, s.as_str()), |s| (true, s));
    if !s
        .chars()
        .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | ':'))
        || s.split_whitespace().any(|w| {
            matches!(
                w,
                "if" | "unless"
                    | "but"
                    | "and"
                    | "or"
                    | "not"
                    | "never"
                    | "maybe"
                    | "possibly"
                    | "probably"
                    | "might"
                    | "could"
                    | "would"
                    | "should"
                    | "perhaps"
                    | "assuming"
                    | "provided"
                    | "tentative"
                    | "tentatively"
                    | "last"
                    | "previously"
                    | "originally"
                    | "yesterday"
                    | "pending"
                    | "subject"
            )
        })
    {
        return Other;
    }
    let (before, after) = match s.split_once(topic) {
        Some(parts) => parts,
        None => return Other,
    };
    let before = ["the ", "our ", "my "]
        .iter()
        .find_map(|article| before.strip_suffix(article))
        .unwrap_or(before);
    let change = if before.is_empty() {
        let Some(predicate) = after.strip_prefix(' ') else {
            return Other;
        };
        let Some(rest) = ["is ", "was ", "has been ", "will be "]
            .iter()
            .find_map(|prefix| predicate.strip_prefix(prefix))
        else {
            return Other;
        };
        if [
            "at ",
            "on ",
            "in ",
            "set for ",
            "scheduled for ",
            "planned for ",
            "back on",
        ]
        .iter()
        .any(|p| rest.starts_with(p))
        {
            return if correction { Change } else { Plan };
        }
        rest
    } else {
        let Some(verb) = before
            .strip_prefix("we ")
            .or_else(|| before.strip_prefix("i "))
            .and_then(|v| v.strip_suffix(' '))
        else {
            return Other;
        };
        return if changed(verb, after) { Change } else { Other };
    };
    let (verb, rest) = change.split_at(change.find(' ').unwrap_or(change.len()));
    if changed(verb, rest) {
        Change
    } else {
        Other
    }
}

fn changed(verb: &str, rest: &str) -> bool {
    match verb {
        "cancelled" | "canceled" | "abandoned" | "scrapped" => rest.is_empty(),
        "rescheduled" | "postponed" | "moved" => {
            (rest.is_empty() && verb != "moved")
                || [" to ", " for ", " until "]
                    .iter()
                    .any(|p| rest.starts_with(p))
        }
        _ => false,
    }
}

impl YantrikDB {
    pub(super) fn prefer_plan_update(
        &self,
        query: &str,
        scored: &mut [RecallResult],
        pack_rids: &HashSet<String>,
    ) -> Result<()> {
        let Some(topic) = subject(query) else {
            return Ok(());
        };
        let head = &scored[..scored.len().min(HEAD)];
        let Some(first) = head.first() else {
            return Ok(());
        };
        if head.len() < 2
            || first.score <= 0.
            || !first.score.is_finite()
            || head.iter().any(|r| pack_rids.contains(&r.rid))
        {
            return Ok(());
        }
        let ids: Vec<_> = head.iter().map(|r| r.rid.as_str()).collect();
        let text = self.fetch_text_metadata_by_rids(&ids)?;
        let mut direct = Vec::new();
        let mut ambiguous_since = f64::NEG_INFINITY;
        for (index, r) in head.iter().enumerate() {
            let Some(tm) = text.get(&r.rid) else {
                return Ok(());
            };
            let kind = evidence(&tm.text, &topic);
            if kind == Evidence::Other {
                if index == 0 {
                    return Ok(());
                }
                // A newer mention we cannot interpret could retract the
                // change. Do not promote the older claim over that evidence.
                if tm.text.to_ascii_lowercase().contains(&topic) {
                    ambiguous_since = ambiguous_since.max(r.created_at);
                }
            }
            if matches!(kind, Evidence::Plan | Evidence::Change) {
                if r.namespace != first.namespace
                    || r.domain != first.domain
                    || r.source != first.source
                    || !r.created_at.is_finite()
                {
                    return Ok(());
                }
                direct.push((index, kind, r.created_at));
            }
        }
        direct.sort_by(|a, b| b.2.total_cmp(&a.2));
        let [(idx, Evidence::Change, when), (_, _, earlier), ..] = direct.as_slice() else {
            return Ok(());
        };
        let idx = *idx;
        if idx == 0
            || when <= earlier
            || *when <= ambiguous_since
            || head[idx].score < 0.8 * first.score
            || head[idx].certainty < first.certainty
        {
            return Ok(());
        }
        // Clear the rank comparator’s 1e-6 quantization boundary
        // and keep the original relative order of every other result.
        scored[idx].score = first.score + 0.000002;
        scored[idx].why_retrieved.push(TAG.into());
        scored[..=idx].rotate_right(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_unqualified_change_to_the_exact_subject_counts() {
        for text in [
            "We cancelled the client dinner.",
            "The client dinner was moved to Monday.",
            "Correction: the client dinner is at the museum.",
            "We postponed the client dinner.",
        ] {
            assert_eq!(evidence(text, "client dinner"), Evidence::Change, "{text}");
        }
        for text in [
            "We never cancelled the client dinner.",
            "The client dinner was cancelled?",
            "We moved the client dinner photos to Drive.",
            "We cancelled the client dinners.",
            "The client dinner might be cancelled.",
            "We cancelled the client dinner if it rained.",
            "They said the client dinner was cancelled.",
            "We cancelled it.",
            "The client dinner was cancelled but it is back on.",
            "We cancelled the client dinner last year.",
        ] {
            assert_ne!(evidence(text, "client dinner"), Evidence::Change, "{text}");
        }
    }

    #[test]
    fn historical_and_ambiguous_requests_stay_out() {
        assert_eq!(
            subject("Is the client dinner still on?").as_deref(),
            Some("client dinner")
        );
        for q in [
            "What was the original plan for the client dinner?",
            "Is it still on?",
            "What is the current plan for the party?",
            "What's the latest status of the client dinner and project review?",
        ] {
            assert_eq!(subject(q), None, "{q}");
        }
    }
}
