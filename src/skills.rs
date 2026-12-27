use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::json;

use crate::llm::{ToolDefinition, ToolFunctionDef};

const MAX_LISTED_FILES: usize = 50;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    /// Directory-derived unique identifier (e.g. `grill-me`, `project-docs`).
    pub id: String,
    /// Human-readable name from YAML frontmatter (falls back to `id`).
    pub name: String,
    /// Concise description from YAML frontmatter.
    pub description: String,
    /// Markdown body of `SKILL.md` (with frontmatter stripped).
    pub body: String,
    /// Canonical host directory containing `SKILL.md` and companion files.
    pub host_dir: PathBuf,
    /// Relative paths of companion files inside `host_dir` (excluding `SKILL.md`).
    pub files: Vec<String>,
}

impl Skill {
    pub fn container_base_dir(&self) -> String {
        format!("/skills/{}", self.id)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    skills: BTreeMap<String, Skill>,
    warnings: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillToolArgs {
    pub id: String,
}

impl SkillRegistry {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Construct a registry directly from pre-built skills (useful for tests).
    pub fn from_skills(skills: Vec<Skill>) -> Self {
        let mut map = BTreeMap::new();
        for s in skills {
            map.insert(s.id.clone(), s);
        }
        Self {
            skills: map,
            warnings: Vec::new(),
        }
    }

    /// Discover skills across user, extra configured, and workspace directories.
    /// Precedence (highest wins on ID collision):
    ///   `<workspace>/.agent/skills` > `extra_dirs` (in order) > `user_skills_dir`.
    pub fn discover(
        workspace: &Path,
        user_skills_dir: Option<&Path>,
        extra_dirs: &[PathBuf],
    ) -> Self {
        let mut reg = Self::default();
        let mut scan_order: Vec<PathBuf> = Vec::new();
        if let Some(u) = user_skills_dir {
            scan_order.push(u.to_path_buf());
        }
        scan_order.extend(extra_dirs.iter().cloned());
        scan_order.push(workspace.join(".agent").join("skills"));

        for root in scan_order {
            if !root.is_dir() {
                continue;
            }
            reg.scan_root(&root);
        }
        reg
    }

    fn scan_root(&mut self, root: &Path) {
        let entries = match fs::read_dir(root) {
            Ok(rd) => rd,
            Err(err) => {
                self.warnings.push(format!(
                    "could not read skills directory {}: {err}",
                    root.display()
                ));
                return;
            }
        };

        let mut dirs: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(String::from) else {
                continue;
            };
            dirs.push((name, path));
        }
        dirs.sort_by(|a, b| a.0.cmp(&b.0));

        for (id, dir) in dirs {
            let skill_file = dir.join("SKILL.md");
            if !skill_file.is_file() {
                continue;
            }
            if !is_valid_skill_id(&id) {
                self.warnings.push(format!(
                    "skipping skill directory '{}': invalid skill id (allowed: ASCII alphanumeric, '-', '_')",
                    dir.display()
                ));
                continue;
            }

            let raw = match fs::read_to_string(&skill_file) {
                Ok(text) => text,
                Err(err) => {
                    self.warnings.push(format!(
                        "skipping skill '{}': failed reading {}: {err}",
                        id,
                        skill_file.display()
                    ));
                    continue;
                }
            };

            let (frontmatter, body) = match parse_skill_markdown(&raw) {
                Ok(parsed) => parsed,
                Err(err) => {
                    self.warnings.push(format!(
                        "skipping skill '{}' ({}): {err}",
                        id,
                        skill_file.display()
                    ));
                    continue;
                }
            };

            let host_dir = fs::canonicalize(&dir).unwrap_or(dir);
            let files = collect_companion_files(&host_dir, MAX_LISTED_FILES);
            let name = frontmatter.name.unwrap_or_else(|| id.clone());

            self.skills.insert(
                id.clone(),
                Skill {
                    id,
                    name,
                    description: frontmatter.description,
                    body,
                    host_dir,
                    files,
                },
            );
        }
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn get(&self, id: &str) -> Option<&Skill> {
        self.skills.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Skill> {
        self.skills.values()
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Return `(host_dir, container_path)` read-only bind-mount pairs (`/skills/<id>`).
    pub fn sandbox_ro_mounts(&self) -> Vec<(PathBuf, PathBuf)> {
        self.skills
            .values()
            .map(|s| (s.host_dir.clone(), PathBuf::from(s.container_base_dir())))
            .collect()
    }

    /// Lightweight skill catalog appended to the system prompt.
    pub fn format_catalog_for_system_prompt(&self) -> String {
        if self.skills.is_empty() {
            return String::new();
        }
        let mut out = String::from(
            "\n\nSkills provide specialized instructions and resources for specific tasks.\n\
             Call the `skill` tool with a matching `id` when the user's request matches a skill's description.\n\
             When a skill is already present in the conversation inside a `<skill_content>` block, do not invoke the `skill` tool for it again.\n\
             <available_skills>\n",
        );
        for skill in self.skills.values() {
            out.push_str(&format!(
                "  <skill>\n    <id>{}</id>\n    <name>{}</name>\n    <description>{}</description>\n  </skill>\n",
                xml_escape(&skill.id),
                xml_escape(&skill.name),
                xml_escape(&skill.description),
            ));
        }
        out.push_str("</available_skills>");
        out
    }

    /// OpenAI tool schema for `skill({ id })` constrained to discovered skill IDs.
    pub fn skill_tool_definition(&self) -> ToolDefinition {
        let ids: Vec<serde_json::Value> = self
            .skills
            .keys()
            .map(|id| serde_json::Value::String(id.clone()))
            .collect();
        ToolDefinition {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "skill".to_string(),
                description: "Load a specialized skill's full instructions and companion resource directory into the conversation when the current task matches its description.".to_string(),
                parameters: json!({
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "enum": ids,
                            "description": "The ID of an available skill from <available_skills>."
                        }
                    },
                    "additionalProperties": false
                }),
            },
        }
    }
}

/// Format a loaded skill for injection into a tool result or direct `/<skill-id>` user turn.
pub fn format_skill_content(skill: &Skill) -> String {
    let base = skill.container_base_dir();
    let mut out = format!(
        "<skill_content name=\"{}\">\n# Skill: {}\n\n{}\n\nBase directory: {}\n\
         Relative paths referenced in this skill (e.g. `references/...`, `scripts/...`) are mounted read-only under `{}` inside the `bash` sandbox.\n",
        xml_escape(&skill.name),
        skill.name,
        skill.body.trim(),
        base,
        base,
    );
    if !skill.files.is_empty() {
        out.push_str("<skill_files>\n");
        for rel in &skill.files {
            out.push_str(&format!("  <file>{base}/{rel}</file>\n"));
        }
        out.push_str("</skill_files>\n");
    }
    out.push_str("</skill_content>");
    out
}

pub(crate) fn is_valid_skill_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

struct SkillFrontmatter {
    name: Option<String>,
    description: String,
}

/// Parse `---` YAML frontmatter (`name`, `description`) and return `(frontmatter, markdown_body)`.
fn parse_skill_markdown(raw: &str) -> Result<(SkillFrontmatter, String), String> {
    let normalized = raw.replace("\r\n", "\n");
    let rest = normalized
        .strip_prefix("---\n")
        .ok_or_else(|| "missing opening '---' YAML frontmatter".to_string())?;

    let mut fm_lines = Vec::new();
    let mut body_start_offset = None;
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim_end_matches('\n').trim();
        offset += line.len();
        if trimmed == "---" {
            body_start_offset = Some(offset);
            break;
        }
        fm_lines.push(line.trim_end_matches('\n'));
    }

    let body_offset =
        body_start_offset.ok_or_else(|| "missing closing '---' YAML frontmatter".to_string())?;
    let body = rest[body_offset..].trim().to_string();

    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut active_multiline_key: Option<&str> = None;
    let mut active_multiline_buf = String::new();

    let flush_multiline = |key: &mut Option<&str>,
                           buf: &mut String,
                           name: &mut Option<String>,
                           description: &mut Option<String>| {
        if let Some(k) = key.take() {
            let val = buf.trim().to_string();
            buf.clear();
            if !val.is_empty() {
                match k {
                    "name" => *name = Some(val),
                    "description" => *description = Some(val),
                    _ => {}
                }
            }
        }
    };

    for line in fm_lines {
        if active_multiline_key.is_some()
            && (line.starts_with(' ') || line.starts_with('\t') || line.trim().is_empty())
        {
            if !active_multiline_buf.is_empty() {
                active_multiline_buf.push(' ');
            }
            active_multiline_buf.push_str(line.trim());
            continue;
        }
        flush_multiline(
            &mut active_multiline_key,
            &mut active_multiline_buf,
            &mut name,
            &mut description,
        );

        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if matches!(val, ">" | ">-" | "|" | "|-") {
                if matches!(key, "name" | "description") {
                    active_multiline_key = Some(if key == "name" { "name" } else { "description" });
                }
            } else {
                let unquoted = unquote_yaml_scalar(val);
                if !unquoted.is_empty() {
                    match key {
                        "name" => name = Some(unquoted),
                        "description" => description = Some(unquoted),
                        _ => {}
                    }
                }
            }
        }
    }
    flush_multiline(
        &mut active_multiline_key,
        &mut active_multiline_buf,
        &mut name,
        &mut description,
    );

    let description = description
        .filter(|d| !d.trim().is_empty())
        .ok_or_else(|| "frontmatter is missing required 'description' field".to_string())?;

    Ok((SkillFrontmatter { name, description }, body))
}

fn unquote_yaml_scalar(val: &str) -> String {
    if val.len() >= 2
        && ((val.starts_with('"') && val.ends_with('"'))
            || (val.starts_with('\'') && val.ends_with('\'')))
    {
        val[1..val.len() - 1].to_string()
    } else {
        val.to_string()
    }
}

fn collect_companion_files(root: &Path, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    collect_files_recursive(root, root, limit, &mut out);
    out.sort();
    out
}

fn collect_files_recursive(root: &Path, dir: &Path, limit: usize, out: &mut Vec<String>) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        if out.len() >= limit {
            break;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_files_recursive(root, &path, limit, out);
        } else if path.is_file() {
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            if rel == Path::new("SKILL.md") {
                continue;
            }
            if let Some(rel_str) = rel.to_str() {
                out.push(rel_str.to_string());
            }
        }
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_skill(root: &Path, id: &str, content: &str) {
        let dir = root.join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("SKILL.md"), content).unwrap();
    }

    #[test]
    fn discovers_skills_with_workspace_precedence_and_companion_files() {
        let tmp = TempDir::new().unwrap();
        let user_dir = tmp.path().join("user_skills");
        let extra_dir = tmp.path().join("extra_skills");
        let workspace = tmp.path().join("workspace");
        let ws_skills = workspace.join(".agent").join("skills");

        write_skill(
            &user_dir,
            "grill-me",
            "---\nname: User Grill\ndescription: User version\n---\nUser body",
        );
        write_skill(
            &extra_dir,
            "project-docs",
            "---\nname: Project Docs\ndescription: >\n  Multi-line\n  description text\n---\n# Docs\nRead references/guide.md",
        );
        fs::create_dir_all(extra_dir.join("project-docs/references")).unwrap();
        fs::write(
            extra_dir.join("project-docs/references/guide.md"),
            "Guide content",
        )
        .unwrap();

        // Workspace overrides user skill with the same id.
        write_skill(
            &ws_skills,
            "grill-me",
            "---\nname: Workspace Grill\ndescription: Workspace override\n---\nWorkspace body",
        );

        let reg = SkillRegistry::discover(&workspace, Some(&user_dir), &[extra_dir]);
        assert!(reg.warnings().is_empty(), "warnings: {:?}", reg.warnings());
        assert_eq!(reg.len(), 2);

        let grill = reg.get("grill-me").unwrap();
        assert_eq!(grill.name, "Workspace Grill");
        assert_eq!(grill.description, "Workspace override");
        assert_eq!(grill.body, "Workspace body");

        let docs = reg.get("project-docs").unwrap();
        assert_eq!(docs.description, "Multi-line description text");
        assert_eq!(docs.files, vec!["references/guide.md"]);

        let formatted = format_skill_content(docs);
        assert!(formatted.contains("Base directory: /skills/project-docs"));
        assert!(formatted.contains("<file>/skills/project-docs/references/guide.md</file>"));

        let catalog = reg.format_catalog_for_system_prompt();
        assert!(catalog.contains("<id>grill-me</id>"));
        assert!(catalog.contains("<id>project-docs</id>"));
    }

    #[test]
    fn malformed_skills_emit_non_fatal_warnings() {
        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let skills_root = ws.join(".agent/skills");

        write_skill(&skills_root, "bad-no-desc", "---\nname: No Desc\n---\nBody");
        write_skill(&skills_root, "bad id!", "---\ndescription: Invalid id\n---\nBody");
        write_skill(
            &skills_root,
            "good-skill",
            "---\ndescription: Valid skill\n---\nHello",
        );

        let reg = SkillRegistry::discover(&ws, None, &[]);
        assert_eq!(reg.len(), 1);
        assert!(reg.get("good-skill").is_some());
        assert_eq!(reg.warnings().len(), 2);
    }
}
