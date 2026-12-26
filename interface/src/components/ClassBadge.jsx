import { classColor, classLabel } from "../constants.js";

export default function ClassBadge({ cls, large = false }) {
  return (
    <span
      className={large ? "badge badge-large" : "badge"}
      style={{ background: classColor(cls) }}
    >
      {classLabel(cls)}
    </span>
  );
}
