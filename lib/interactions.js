import { createReadStream } from "node:fs";

function* records(text) {
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"' && field.length === 0) quoted = true;
    else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      yield row;
      row = [];
    } else field += char;
  }
  if (field.length || row.length) {
    row.push(field);
    yield row;
  }
}

function columnIndexes(header, userColumn, itemColumn, fields, featureColumns) {
  const names = new Map(header.map((name, index) => [name.replace(/^\uFEFF/, "").trim(), index]));
  const userIndex = names.get(userColumn);
  const itemIndex = names.get(itemColumn);
  if (userIndex === undefined || itemIndex === undefined) {
    throw new Error(`CSV must contain configured columns "${userColumn}" and "${itemColumn}"`);
  }
  const fieldIndexes = Object.fromEntries(fields.map((field) => {
    const index = names.get(field);
    if (index === undefined) throw new Error(`CSV does not contain configured field "${field}"`);
    return [field, index];
  }));
  const featureIndexes = { user: {}, item: {} };
  for (const side of ["user", "item"]) {
    for (const [feature, column] of Object.entries(featureColumns?.[side] ?? {})) {
      const index = names.get(column);
      if (index === undefined) throw new Error(`CSV does not contain configured feature column "${column}"`);
      featureIndexes[side][feature] = index;
    }
  }
  return { userIndex, itemIndex, fieldIndexes, featureIndexes };
}

function interactionFromRow(row, indexes) {
  const userId = row[indexes.userIndex]?.trim();
  const itemId = row[indexes.itemIndex]?.trim();
  if (!userId || !itemId) return null;
  const result = { userId, itemId };
  for (const [field, index] of Object.entries(indexes.fieldIndexes)) result[field] = row[index] ?? "";
  for (const side of ["user", "item"]) {
    const features = Object.fromEntries(Object.entries(indexes.featureIndexes[side])
      .map(([feature, index]) => {
        const value = row[index] ?? "";
        if (value.startsWith("[") && value.endsWith("]")) {
          try { return [feature, JSON.parse(value)]; } catch {}
        }
        return [feature, value];
      }));
    if (Object.keys(features).length) result[`${side}Features`] = features;
  }
  return result;
}

/** Parse CSV text into generic { userId, itemId } interactions. */
export function parseInteractionsCsv(text, {
  userColumn = "userId", itemColumn = "itemId", fields = [], featureColumns = {},
} = {}) {
  const rows = records(text);
  const header = rows.next().value;
  if (!header) return [];
  const indexes = columnIndexes(header, userColumn, itemColumn, fields, featureColumns);
  const result = [];
  for (const row of rows) {
    const interaction = interactionFromRow(row, indexes);
    if (interaction) result.push(interaction);
  }
  return result;
}

/**
 * Read interactions from a CSV without loading the whole file. Returns a
 * repeatable async-iterable factory suitable for model.fitStream().
 */
export function readInteractionsCsv(path, {
  userColumn = "userId",
  itemColumn = "itemId",
  fields = [],
  featureColumns = {},
  chunkSize = 64 * 1024,
} = {}) {
  if (!Number.isInteger(chunkSize) || chunkSize <= 0) throw new RangeError("chunkSize must be a positive integer");
  return async function* interactionSource() {
    let header;
    let indexes;
    let field = "";
    let row = [];
    let quoted = false;
    let pendingCR = false;
    let carry = "";
    const emitRow = () => {
      row.push(field);
      field = "";
      const current = row;
      row = [];
      return current;
    };
    for await (const chunk of createReadStream(path, { encoding: "utf8", highWaterMark: chunkSize })) {
      const text = carry + chunk;
      carry = "";
      let limit = text.length;
      if (limit > 0 && text[limit - 1] === '"' && quoted &&
          (limit < 2 || text[limit - 2] !== '"')) {
        carry = '"';
        limit--;
      }
      for (let i = 0; i < limit; i++) {
        const char = text[i];
        if (pendingCR) {
          pendingCR = false;
          if (char === "\n") continue;
        }
        if (quoted) {
          if (char === '"' && text[i + 1] === '"') {
            field += '"';
            i++;
          } else if (char === '"') quoted = false;
          else field += char;
        } else if (char === '"' && field.length === 0) quoted = true;
        else if (char === ",") {
          row.push(field);
          field = "";
        } else if (char === "\n" || char === "\r") {
          const current = emitRow();
          if (!header) {
            header = current;
            indexes = columnIndexes(header, userColumn, itemColumn, fields, featureColumns);
          } else {
            const interaction = interactionFromRow(current, indexes);
            if (interaction) yield interaction;
          }
          if (char === "\r") pendingCR = true;
        } else field += char;
      }
    }
    if (carry) quoted = false;
    if (field.length || row.length) {
      const current = emitRow();
      if (!header) {
        header = current;
        indexes = columnIndexes(header, userColumn, itemColumn, fields, featureColumns);
      } else {
        const interaction = interactionFromRow(current, indexes);
        if (interaction) yield interaction;
      }
    }
    if (!header) throw new Error("CSV file is empty");
  };
}
