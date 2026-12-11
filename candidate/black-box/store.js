/**
 * PROJECT ATLAS — Engineering Black Box Persistent Store (Level 2)
 *
 * Isomorphic (Node.js + Browser) persistent handover store:
 *   - In Node.js (CLI / validator): reads/writes `candidate/black-box/handover.json`
 *     atomically (temp file + rename + backup recovery) and mirrors `data.json` for the dashboard.
 *   - In the browser (3D Dashboard): reads/writes via `/api/black-box` without Node built-ins.
 */

const VALID_STATUSES = new Set(['verified', 'outdated', 'contradicted', 'open']);
const IS_NODE = typeof process !== 'undefined' && Boolean(process.versions?.node);

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: 'candidate/black-box/handover.json',
  message: 'Persistent JSON Black Box store active (Node atomic fs + Browser /api/black-box).',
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

let _nodeDeps = null;
async function getNodeDeps() {
  if (_nodeDeps) return _nodeDeps;
  const fsMod = 'node:' + 'fs';
  const pathMod = 'node:' + 'path';
  const urlMod = 'node:' + 'url';
  const [fs, path, url] = await Promise.all([
    import(/* @vite-ignore */ fsMod),
    import(/* @vite-ignore */ pathMod),
    import(/* @vite-ignore */ urlMod),
  ]);
  const dir = path.dirname(url.fileURLToPath(import.meta.url));
  _nodeDeps = {
    fs,
    path,
    dir,
    defaultStorePath: path.join(dir, 'handover.json'),
    backupPath: path.join(dir, 'handover.backup.json'),
    dashboardDataPath: path.join(dir, 'data.json'),
  };
  return _nodeDeps;
}

async function readStore(customPath) {
  if (!IS_NODE) {
    try {
      const res = await fetch('/api/black-box');
      const json = await res.json();
      if (json?.ok && isValidStore(json.data)) {
        return { ok: true, recovered: false, data: json.data };
      }
    } catch {
      // Fall through to default store
    }
    return { ok: true, recovered: true, data: defaultStore() };
  }

  const { fs, defaultStorePath, backupPath } = await getNodeDeps();
  const storePath = customPath || defaultStorePath;
  const backup = customPath ? `${customPath}.backup` : backupPath;

  for (const candidate of [storePath, backup]) {
    try {
      if (fs.existsSync(candidate)) {
        const parsed = JSON.parse(fs.readFileSync(candidate, 'utf8'));
        if (isValidStore(parsed)) {
          return { ok: true, recovered: candidate !== storePath, data: parsed };
        }
      }
    } catch {
      // Try backup or fallback
    }
  }
  return { ok: true, recovered: true, data: defaultStore() };
}

async function writeStoreAtomic(data, customPath) {
  data.updatedAt = new Date().toISOString();

  if (!IS_NODE) {
    await fetch('/api/black-box', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    return;
  }

  const { fs, path, defaultStorePath, backupPath, dashboardDataPath } = await getNodeDeps();
  const storePath = customPath || defaultStorePath;
  const backup = customPath ? `${customPath}.backup` : backupPath;
  const payload = `${JSON.stringify(data, null, 2)}\n`;
  const tmpPath = `${storePath}.${process.pid}.tmp`;

  fs.mkdirSync(path.dirname(storePath), { recursive: true });
  if (fs.existsSync(storePath)) {
    try {
      fs.copyFileSync(storePath, backup);
    } catch {
      // Best-effort backup
    }
  }
  fs.writeFileSync(tmpPath, payload, 'utf8');
  fs.renameSync(tmpPath, storePath);

  if (!customPath) {
    try {
      fs.writeFileSync(dashboardDataPath, payload, 'utf8');
    } catch {
      // Best-effort mirror for dashboard /api/black-box
    }
  }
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
  const { data } = await readStore(options.storePath);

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

  await writeStoreAtomic(data, options.storePath);
  return { ok: true, implemented: true, entry: normalized };
}

/**
 * List stored engineering context entries.
 * @param {{ storePath?: string }} [options]
 */
export async function listEntries(options = {}) {
  const { data, recovered } = await readStore(options.storePath);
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
  const { data } = await readStore(options.storePath);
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
  const { data } = await readStore(options.storePath);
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
  await writeStoreAtomic(data, options.storePath);
  return { ok: true, implemented: true, shiftHandover: data.shiftHandover };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 * Separates verified facts from outdated/contradicted claims with citations and operational state.
 * @param {{ storePath?: string }} [options]
 */
export async function exportHandover(options = {}) {
  const { data, recovered } = await readStore(options.storePath);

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
