// CodecOPSD nodes are drawn with a red title bar so they stand out from ComfyUI's native MiniMax-H3 nodes.
import { app } from "../../scripts/app.js";

const TITLE = "#b91c1c";
const BODY = "#3b1a1a";

function paint(node) {
  const cls = String(node?.comfyClass || node?.type || "");
  if (!cls.startsWith("CodecOPSD")) return;
  node.color = TITLE;
  node.bgcolor = BODY;
}

// The reference video (the condition) is shown inside Load Video as soon as a
// workflow is opened: the frontend builds the video preview only when the file widget's callback runs, which a loaded
// workflow does not trigger.
const VIDEO_LOADERS = ["LoadVideo"];
function showVideo(node) {
  if (!VIDEO_LOADERS.includes(String(node?.comfyClass || node?.type || ""))) return;
  const w = node.widgets?.find((x) => x.name === "file");
  if (w?.value) setTimeout(() => w.callback?.(w.value), 0);
}

// A workflow (or a browser draft) saved with older values would fail the server's checks: the old sizing names are
// mapped to the new ones (any other unknown name falls back to the default), and an old drop share (0.66) becomes a
// percent (66).
const SIZE_WIDGETS = ["picture_size", "video_size"];
const LEGACY_SIZES = { Official: "Official setting", Original: "Exact input size" };
function fixValues(node) {
  if (String(node?.comfyClass || node?.type || "") !== "CodecOPSDRef2VAEncode") return;
  for (const w of node.widgets || []) {
    const values = w.options?.values;
    if (SIZE_WIDGETS.includes(w.name) && Array.isArray(values) && !values.includes(w.value))
      w.value = values.includes(LEGACY_SIZES[w.value]) ? LEGACY_SIZES[w.value] : values[0];
    if (w.name === "drop_rate" && typeof w.value === "number" && w.value > 0 && w.value < 1) w.value = Math.round(w.value * 100);
  }
}

// Options that do nothing in the chosen codec_pruning mode are greyed out: the drop rate is used by "priority" only,
// and with "off" nothing is dropped, so vlm_drop has no effect either. The sizing options always apply.
const PRUNING_NODES = ["CodecOPSDRef2VAEncode", "CodecOPSDImageConditioning"];
function linkPruning(node) {
  if (!PRUNING_NODES.includes(String(node?.comfyClass || node?.type || ""))) return;
  const mode = node.widgets?.find((w) => w.name === "codec_pruning");
  if (!mode || mode.__codecopsdLinked) return;
  const apply = () => {
    for (const w of node.widgets || []) {
      if (w.name === "drop_rate") w.disabled = mode.value !== "priority";
      if (w.name === "vlm_drop") w.disabled = mode.value === "off";
    }
    node.setDirtyCanvas?.(true, true);
  };
  const callback = mode.callback;
  mode.callback = function (...args) {
    const r = callback?.apply(this, args);
    apply();
    return r;
  };
  mode.__codecopsdLinked = true;
  apply();
}

function setup(node) { paint(node); showVideo(node); fixValues(node); linkPruning(node); }

app.registerExtension({
  name: "codecopsd.colors",
  nodeCreated(node) { setup(node); },      // nodes added from the menu or search
  loadedGraphNode(node) { setup(node); },  // nodes of a loaded workflow
});
