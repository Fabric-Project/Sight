> Frame-contract update: the owner-mediated readback and resource rules below supersede historical descriptions of dedicated synchronous buffers in the crash discussion. Deferred results use Fabric's graph-scoped addCompletion API: owner-side decoding stages typed sends, and the next matching CPU execution publishes them. Metal callbacks never mutate node state.

# MPS Execution Architecture

What every MPS SPM package (MPS-MediaPipe, MPS-ZipDepth, and any future one) and every Fabric node that wraps one is required to do — settled, not up for silent re-litigation.

## Contents

1. [Who owns a command buffer, who commits it](#who-owns-a-command-buffer-who-commits-it)
2. [The crash this caused, and the actual fix](#the-crash-this-caused-and-the-actual-fix)
3. [What every MPS SPM package must expose](#what-every-mps-spm-package-must-expose)
4. [What every Fabric node built on one must do](#what-every-fabric-node-built-on-one-must-do)
5. [Sync vs. async — the real tradeoff](#sync-vs-async--the-real-tradeoff)
6. [API symmetry between packages](#api-symmetry-between-packages)

## Who owns a command buffer, who commits it

**RULE: A command buffer is committed exactly once, by whoever created it — never by code it merely passes through.**

Fabric's shared per-frame buffer is supplied by `GraphRenderer.makeCommandBuffer()` (including the display renderer's command-buffer factory). Nodes encode preprocessing, models and readback into this same buffer. For same-frame CPU results, `GraphRenderer.waitForGPUResults(commandBuffer:)` captures the current underlying segment, commits-and-continues the stable wrapper, waits/checks that segment, and leaves downstream encoding on the wrapper. Nodes never create a dedicated buffer to bypass upstream graph work. Only the frame owner presents and commits the final segment.

**RULE: An MPS SPM package never wraps, and never commits, the command buffer it's given. Full stop.**

`encode()`/`submit()` take an `MPSCommandBuffer` directly (not `MTLCommandBuffer`) and use exactly the instance the caller passed in — no internal `MPSCommandBuffer(commandBuffer:)` construction, no `commit:` parameter, no call to `.commit()` or `.commitAndContinue()` anywhere in package code. Committing is entirely the caller's decision and the caller's action, on an object only the caller holds.

## The crash this caused, and the actual fix

Real crash, from the synchronous branch of `MediaPipeFaceDetectionNode.detect()`, before this design was settled:

```
#6  -[_MTLCommandBuffer addCompletedHandler:] (assertion)
#7  -[CaptureMTLCommandBuffer _preCommitWithIndex:]
#8  -[CaptureMTLCommandBuffer commit]
#11 MediaPipeFaceDetectionNode.detect(...) — targetBuffer.commit()
```

That signature — an assertion *inside Metal's own commit bookkeeping* — meant `targetBuffer` was already committed by the time the node's explicit `.commit()` ran. At the time, the node passed a plain `MTLCommandBuffer` into the package, and the package internally did `MPSCommandBuffer(commandBuffer: commandBuffer)` to satisfy `MPSGraphExecutable.encode(to:)`'s type requirement. `MPSGraphExecutable.encode(to:)` can call `commitAndContinue()` on that buffer internally, depending on the compiled graph (deterministic per graph, not random). When it did, it committed the underlying buffer and continued on a new one — but only the package's temporary, internal wrapper knew about the continuation. The node was still holding its own separate reference to the original (now-committed) buffer, and its later `.commit()` call crashed on it.

**The actual fix is not "let the package commit for you" — an earlier `commit: Bool` design was tried and rejected for exactly that reason.** The real fix is that the package must never create that second, temporary wrapper in the first place. If the caller passes in the *one* `MPSCommandBuffer` instance it already owns, and the package uses that exact instance with no wrapping, then whatever `commitAndContinue()` does internally happens to the object the caller is holding. An `MPSCommandBuffer`'s contract is specifically to remain valid and commit-able across such continuations — so the caller's own later `.commit()` call, on that same instance, is always correct, regardless of how many internal continuations happened underneath it.

This is also why Fabric's shared per-frame buffer is created as a genuine `MPSCommandBuffer` at its single point of creation (`GraphRenderer.preDraw()`) rather than wrapped locally by whichever node happens to call an MPS package first: only one wrapper may ever exist for a given buffer's lifetime, held by whoever also performs its final commit. Wrapping it anywhere else — inside a node, inside a package — creates a second instance nothing downstream knows about, and reintroduces the same crash somewhere else in the frame.

## What every MPS SPM package must expose

**`run(inputBuffer:)`**
- Fully synchronous, CPU readback.
- `throws` — validates buffer size before touching the GPU.
- Not buffer-based: manages its own command queue submission internally, so it has no caller-buffer ownership question at all.

**`submit(..., commandBuffer: MPSCommandBuffer, completion:)`**
- Async, CPU-readback via completion.
- `throws` for invalid input (bad size, wrong device) — never silently folded into backpressure.
- Returns `false` (not an error) only when every in-flight slot is busy.
- Uses the caller's `MPSCommandBuffer` as-is; never commits it.

**`encode(..., commandBuffer: MPSCommandBuffer)`**
- GPU-resident, no CPU readback at all.
- Same validation and backpressure contract as `submit()`.
- Slot releases on the buffer's actual GPU completion, not a CPU wait.
- Uses the caller's `MPSCommandBuffer` as-is; never commits it.

**Validation, every entry point**
- Input buffer length checked against the tensor's required bytes.
- Each output buffer length checked individually.
- Command buffer's device checked against the model's device.
- All of it `throws` — a wrong-sized buffer is a programmer error, not transient state.

| Method | Real error | All slots busy |
|---|---|---|
| `run()` | `throws` | blocks briefly (sync anyway) |
| `submit()` | `throws` | returns `false`, doesn't throw |
| `encode()` | `throws` | returns `false`, doesn't throw |

The split matters: an invalid call is a bug, surfaced immediately. Backpressure is expected, recoverable state — a dropped frame, not an exception.

## What every Fabric node built on one must do

**DO** encode async work directly onto Fabric's shared per-frame command buffer. Recover the real `MPSCommandBuffer` instance with `commandBuffer as? MPSCommandBuffer` (a cast, not a new wrapper — `GraphRenderer.preDraw()` guarantees it already is one) and pass that into `encode()`/`submit()`. Never commit it — it isn't this node's buffer.

**DO**, for a synchronous result, encode onto the same frame wrapper, end active encoders and call `renderer.waitForGPUResults(commandBuffer:)`. The renderer submits the current underlying segment, waits for that captured segment and continues the logical frame. Read outputs only after it succeeds. This includes upstream graph work; a dedicated inference buffer would bypass it.

**NEVER** locally wrap or commit the supplied buffer. Only the renderer coordinates continuation boundaries and the final frame commit/presentation.

**DO** give each pending invocation its own numerical output/readback storage. Retaining one shared buffer does not protect its bytes from the next invocation. Use `try commandBuffer.addCompletion { output.send(decodedResult) }` through `MPSFrameEncoding.complete`; Fabric processes the body on the owner and stages the normal typed sends. Capture invocation values, including image presentation dimensions, before queuing delivery. Reset pending delivery when timing, model or sequence changes invalidate it.

**DO** retain pooled image ownership through every pending segment. Fabric's texture-recycling scopes protect images across graph executions and command-buffer segments; explicit captures remain useful for package-owned resources or uses outside that traversal. Metal resource retention alone is not a texture-pool lease.

## Sync vs. async — the real tradeoff

**Asynchronous / next frame**
- No CPU wait. The latest completed result is consumed on a later execution, possibly more than one frame later if the GPU is behind.
- Pending requests use independent storage. Callback threads never mutate node outputs or cached result state.
- Caller-owned graph encoding accepts every invocation under Fabric's logical-frame admission. Only standalone package result/submission APIs retain their own bounded capacity.

**Synchronous / same frame**
- The CPU waits for the entire encoded prefix required by that result, not merely this model's isolated GPU time.
- Submission remains in graph order on the existing frame wrapper; downstream work continues in a new segment.
- If package scratch is held by earlier uncommitted frame work, the owner submits/waits for that prefix and retries. No semaphore waits for an uncommitted producer.

Saved `MPSInferenceTiming` values remain `synchronous` / `asynchronous`. Iterator preserves the selected timing; Fabric restores a separate output state per nested iteration context. Landmark filters are bypassed across unrelated iterated subjects. Request-owned crop/numerical/readback storage replaces fixed inference slots in caller-owned encoding paths, so later invocations cannot overwrite earlier CPU reads or silently disappear at a per-model limit. Trackers remain one ordered causal sequence per node: scoped output delivery does not create an independent tracker for each subject. Only standalone package calls retain their own bounded admission; Fabric owns logical-frame admission for graph work.

Image-only nodes (Zip Depth, Selfie Segmentation masks and GPU effects) continue encoding directly in graph order without CPU readback or a timing switch.

## API symmetry between packages

MPS-ZipDepth and MPS-MediaPipe match on every point above: same method shapes, same `MPSCommandBuffer` parameter, same validation and error handling. Caller-owned encoding relies on host frame admission; standalone run/submit methods retain bounded slots. The one deliberate difference is `outputBuffer:` (singular) in ZipDepth vs. `outputBuffers: [MTLBuffer]` in MediaPipe — not an inconsistency, just each model's real tensor count (one output vs. several). Forcing ZipDepth into an array-of-one would be ceremony with no benefit.

Depth Calibration has no CPU result to defer: a GPU fit writes an invocation-owned coefficient buffer, then the GPU remap consumes it. Pose segmentation similarly encodes its projection before CPU decoding; completion callbacks never encode GPU work.
