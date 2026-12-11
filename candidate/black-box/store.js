/**
 * PROJECT ATLAS — Engineering Black Box Persistent Store (Level 2)
 *
 * File-backed persistent handover store (`candidate/black-box/handover.json`)
 * with atomic writes, schema validation, and safe recovery from corrupted/inconsistent state.
 * Shared with `candidate/black-box/black_box.py` so JS and Python tools see identical state.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const STORE_PATH = path.join(__dirname, 'handover.json');
const BACKUP_PATH = path.join(__dirname, 'handover.backup.json');

const VALID_STATUSES = new Set(['verified', 'outdated', 'contradicted', 'open']);

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: 'candidate/black-box/handover.json',
  message: 'Persistent JSON Black Box store active (atomic writes + state/handover support).',
};

function defaultStore() {
  return {
    schemaVersion: 1,
    workcell: 'ATLAS-6R Cell 04',
    updatedAt: new Date().toISOString(),
    shiftHandover: {
      fromShift: 'Unknown',
      robotState: {},
      taskProgress: { openTasks: [] },
      keyFiles: [],
    },
    entries: [],
  };
}

function isValidStore(obj) {
  return Boolean(
    obj &&
    typeof obj === 'object' &&
    Array.isArray(obj.entries) &&
    obj.shiftHandover &&
    typeof obj.shiftHandover === 'object'
  );
}

function readStore(storePath = STORE_PATH) {
  try {
    if (fs.existsSync(storePath)) {
      const parsed = JSON.parse(fs.readFileSync(storePath, 'utf8'));
      if (isValidStore(parsed)) return { ok: true, recovered: false, data: parsed };
    }
  } catch {
    // Fall through to backup recovery
  }

  const backup = storePath === STORE_PATH ? BACKUP_PATH : `${storePath}.backup`;
  try {
    if (fs.existsSync(backup)) {
      const parsed = JSON.parse(fs.readFileSync(backup, 'utf8'));
      if (isValidStore(parsed)) return { ok: true, recovered: true, data: parsed };
    }
  } catch {
    // Fall through to clean default
  }

  return { ok: true, recovered: true, data: defaultStore() };
}

function writeStoreAtomic(data, storePath = STORE_PATH) {
  data.updatedAt = new Date().toISOString();
  const payload = `${JSON.stringify(data, null, 2)}\n`;
  const tmpPath = `${storePath}.${process.pid}.tmp`;
  const backupPath = storePath === STORE_PATH ? BACKUP_PATH : `${storePath}.backup`;

  fs.mkdirSync(path.dirname(storePath), { recursive: true });
  if (fs.existsSync(storePath)) {
    try {
      fs.copyFileSync(storePath, backupPath);
    } catch {
      // Best-effort backup
    }
  }
  fs.writeFileSync(tmpPath, payload, 'utf8');
  fs.renameSync(tmpPath, storePath);
}

/**
 * Save (insert or update by id) a contextual engineering record.
 * @param {object} entry
 * @param {{ storePath?: string }} [options]
 */
export async function saveEntry(entry, options = {}) {
  if (!entry || typeof entry !== 'object' || !entry.title || !entry.summary) {
    return {
      ok: false,
      implemented: true,
      message: 'Entry requires at least `title` and `summary`.',
    };
  }
  const status = VALID_STATUSES.has(entry.status) ? entry.status : 'open';
  const storePath = options.storePath || STORE_PATH;
  const { data } = readStore(storePath);

  const normalized = {
    id: entry.id || `BB-${String(data.entries.length + 1).padStart(3, '0')}`,
    status,
    category: entry.category || 'general',
    title: String(entry.title),
    summary: String(entry.summary),
    ...(entry.supersededBy ? { supersededBy: String(entry.supersededBy) } : {}),
    citations: Array.isArray(entry.citations) ? entry.citations.map(String) : [],
    tags: Array.isArray(entry.tags) ? entry.tags.map(String) : [],
    updatedAt: new Date().toISOString(),
  };

  const idx = data.entries.findIndex((e) => e.id === normalized.id);
  if (idx >= 0) data.entries[idx] = normalized;
  else data.entries.push(normalized);

  writeStoreAtomic(data, storePath);
  return { ok: true, implemented: true, entry: normalized };
}

/**
 * List stored engineering context entries.
 * @param {{ storePath?: string }} [options]
 */
export async function listEntries(options = {}) {
  const storePath = options.storePath || STORE_PATH;
  const { data, recovered } = readStore(storePath);
  return {
    ok: true,
    implemented: true,
    recovered,
    count: data.entries.length,
    entries: data.entries,
  };
}

/**
 * Query relevant context entries by status, category, tag, file/citation, or free-text keyword.
 * @param {{ status?: string, category?: string, tag?: string, text?: string, file?: string }} [query]
 * @param {{ storePath?: string }} [options]
 */
export async function queryEntries(query = {}, options = {}) {
  const storePath = options.storePath || STORE_PATH;
  const { data } = readStore(storePath);
  const qStatus = query.status ? String(query.status).toLowerCase() : null;
  const qCat = query.category ? String(query.category).toLowerCase() : null;
  const qTag = query.tag ? String(query.tag).toLowerCase() : null;
  const qText = (query.text || query.file || '').toString().toLowerCase().trim();

  const matches = data.entries.filter((e) => {
    if (qStatus && String(e.status).toLowerCase() !== qStatus) return false;
    if (qCat && String(e.category).toLowerCase() !== qCat) return false;
    if (qTag && !(e.tags || []).some((t) => String(t).toLowerCase() === qTag)) return false;
    if (qText) {
      const hay = [
        e.id,
        e.title,
        e.summary,
        e.category,
        ...(e.citations || []),
        ...(e.tags || []),
      ]
        .join(' ')
        .toLowerCase();
      if (!hay.includes(qText)) return false;
    }
    return true;
  });

  return { ok: true, implemented: true, count: matches.length, entries: matches };
}

/**
 * Update persistent robot/task operational handover state safely.
 * @param {object} patch
 * @param {{ storePath?: string }} [options]
 */
export async function updateOperationalState(patch = {}, options = {}) {
  const storePath = options.storePath || STORE_PATH;
  const { data } = readStore(storePath);
  data.shiftHandover = {
    ...data.shiftHandover,
    ...patch,
    robotState: {
      ...(data.shiftHandover.robotState || {}),
      ...(patch.robotState || {}),
    },
    taskProgress: {
      ...(data.shiftHandover.taskProgress || {}),
      ...(patch.taskProgress || {}),
    },
  };
  writeStoreAtomic(data, storePath);
  return { ok: true, implemented: true, shiftHandover: data.shiftHandover };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 * Separates verified facts from outdated/contradicted claims with citations and operational state.
 * @param {{ storePath?: string }} [options]
 */
export async function exportHandover(options = {}) {
  const storePath = options.storePath || STORE_PATH;
  const { data, recovered } = readStore(storePath);

  const verifiedFacts = data.entries.filter((e) => e.status === 'verified');
  const outdatedOrFalse = data.entries.filter(
    (e) => e.status === 'outdated' || e.status === 'contradicted'
  );
  const openItems = data.entries.filter((e) => e.status === 'open');

  return {
    ok: true,
    implemented: true,
    recovered,
    summary: {
      workcell: data.workcell,
      updatedAt: data.updatedAt,
      shiftHandover: data.shiftHandover,
      verifiedFacts,
      outdatedOrContradictedClaims: outdatedOrFalse,
      openItems,
    },
  };
}
