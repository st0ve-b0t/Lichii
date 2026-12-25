import { bytes, plural } from "./format.js";
import { row } from "./parts.js";

const KIB = 1024;
const MIB = 1024 ** 2;
const has = (value) => typeof value === "number";
const size = (value, unit) => (has(value) ? bytes(value * unit) : "");

/** What an automatic report says about memory and about graphics that didn't start. A report can leave out any number. */
export function numberRows({ memory, graphics_start: start }) {
  const { pc_limit_mib: limit, pc_left_mib: left, pc_lichii_mib: lichii, graphics_used_mib: used, graphics_available_mib: available, refused_pc_kib: pc, refused_graphics_kib: graphics } = memory ?? {};
  const [first, ...rest] = [has(left) && `${size(left, MIB)} left`, has(limit) && `${size(limit, MIB)} limit`, has(lichii) && `Lichii used ${size(lichii, MIB)}`].filter(Boolean);
  const [inUse, ofAll] = [has(used) && `${size(used, MIB)} used`, has(available) && `Lichii may use ${size(available, MIB)}`].filter(Boolean);
  const [refused, also] = [has(graphics) && `${size(graphics, KIB)} of graphics memory`, has(pc) && `${size(pc, KIB)} of PC memory`].filter(Boolean);
  const [error, cards] = [start?.error, has(start?.cards) && `${plural(start.cards, "graphics card")} found`].filter(Boolean);
  return [row("PC memory", first, rest.join(", ")), row("Graphics memory", inUse, ofAll), row("Refused request", refused, also), row("Graphics start", error, cards)].filter(Boolean);
}
