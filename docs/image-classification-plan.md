# Image classification implementation plan

Status: implemented. This document records the design and implementation milestones. See [Image classification](image-classification.md) for the shipped workflow, limits, and examples. Later Builder updates also add manual text samples and ZIP image imports through the shared entry-method controls.

## Outcome and scope

Add an **Image classification** option alongside **Text classification** in the Builder. A user creates labels, uploads labeled images, validates the dataset, trains a classifier, reviews its evaluation, tries new images, creates a classifier API key, and downloads a complete Python or ONNX bundle.

The first release supports one label per image, with binary and multiclass classifiers. It targets datasets of 10–20 images in total. Start with JPEG, PNG, and static WebP uploads. Keep the existing text workflow and saved classifiers compatible.

Internally, use a frozen, revision-pinned `facebook/dinov2-small` encoder and train only a regularized linear head. The encoder does not learn from the uploaded images. Meta documents frozen features with logistic regression as a supported downstream use, and the small model produces 384-dimensional features. See the [official model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).

Product copy and generated client examples should say “image classifier” and “train on your labeled images.” Encoder names and training-method choices stay in internal metadata, rather than becoming user-facing settings.

## Small dataset policy

Ten or twenty images can support an initial experiment when the labels are visually distinct. They cannot establish a general accuracy guarantee. The useful count is independent examples **per class**, including variation in backgrounds, lighting, viewpoints, and subject appearance.

- Recommend at least five independent images per label for the initial workflow; 10 total images is a reasonable starting dataset for two labels, rather than ten labels.
- Retain the existing grouped holdout and training-only validation strategy. With the current split implementation, require at least three independent groups per label; reject datasets that cannot produce valid training, validation, and test partitions, explaining which label needs more examples.
- Show the actual training and test counts per label. For example, a balanced, independent 20-image binary dataset yields four test images at the current 20% holdout setting, so one mistake changes accuracy by 25 percentage points.
- Fit the saved head to the training partition, matching the reported evaluation. Do not silently retrain it on the holdout after reporting results.
- Group duplicate images, related photos of the same subject, and any derived variants together before splitting. Detect exact duplicates automatically using decoded, oriented pixel content; let users supply or assign groups for related images. Reject conflicting labels for duplicate content.
- Present accuracy, macro-F1, per-class support, a confusion matrix, and mistaken-image thumbnails. Describe small holdouts as uncertain and probabilities as scores rather than calibrated confidence.

## Proposed architecture

Keep modality-specific input handling and feature extraction behind small interfaces, while sharing the existing linear training, grouped evaluation, worker lifecycle, key management, and export preparation.

| Area | Planned change |
| --- | --- |
| `image_data.py` (new), `data.py` | Image manifests and validation; reuse grouping and splitting without requiring a `text` field. |
| `image_processing.py` (new), `image_features.py` (new) | One deterministic image preprocessing implementation and a frozen image encoder with embedding caching. |
| `pipeline.py`, `linear.py` | Share training and evaluation over feature matrices; keep text-specific feature fitting inside its adapter. |
| `classifier.py` | Dispatch inference by saved input type while preserving existing text calls and label order. |
| `workspace.py`, `web_worker.py` | Image storage, immutable run snapshots, compatible persistence migration, modality dispatch, and progress. |
| `web.py`, `reference.py`, `plans.py` | Bounded image uploads, public predictions, metadata, server-controlled quotas, and OpenAPI. |
| `exports.py`, `bundle_runtime.py` | Complete image bundles with matching preprocessing and predictions. |
| `frontend/src/main.jsx`, `developer.jsx`, `home.jsx` | Builder selection, labeled upload grid, image results and playground, applicable examples, and API reference. |

### Dataset and artifact identity

Add `input_type: text | image` to dataset, run, and model metadata. A missing value in an existing record means text. Use an explicit, versioned migration with column names in SQL inserts; the current dataset insertion depends on positional columns.

An image dataset contains a manifest of stable example IDs, labels, group IDs, internal image references, and content hashes. Persist blobs under workspace storage, accessed through authenticated workspace routes. User filenames are display metadata, not filesystem paths. Snapshot the manifest and referenced content immutably when queuing training, so later dataset changes cannot change a run.

Introduce an artifact version for image inputs while retaining loaders for schema versions 1 and 2. Save encoder identity and revision, pooling, feature normalization, image preprocessing policy, label order, head parameters, dependency versions, dataset fingerprint, and split identities. Keep retired lexical methods retired in the product.

### Image preprocessing and features

1. Decode and verify the actual image format. Apply EXIF orientation, convert grayscale to RGB, and composite transparency against a recorded background color. Reject corrupt, animated, unsupported, or oversized inputs with useful errors.
2. Pin the processor settings. The published small-model processor uses shortest-edge resize to 256, a 224 × 224 center crop, rescaling, and channel normalization. Use this deterministic policy initially and show the processed crop in the preview, so users can see what the classifier receives. See the [processor configuration](https://huggingface.co/facebook/dinov2-small/blob/main/preprocessor_config.json).
3. Implement preprocessing once using Pillow and NumPy, ship that same implementation in bundles, and check it against the pinned processor. Record interpolation, rounding, crop, channel, and normalization rules to prevent differences between hosted and exported predictions.
4. Extract the 384-dimensional CLS feature in evaluation/inference mode and L2-normalize it. Train the existing binary or multinomial logistic head, selecting regularization using training folds only. If feature preprocessing ever learns parameters, fit those within each fold.
5. Cache features by image content, encoder revision, preprocessing version/configuration, pooling, and normalization. Frozen, deterministic features may be computed once before splitting; head fitting and parameter selection must respect the split.

Add explicit image decoding dependencies to the appropriate requirements files. Cache the pinned model and support the existing offline setting. Measure CPU extraction time, cold loading, inference latency, and memory before making performance claims; a GPU can remain optional.

## Implementation milestones

### 1. Prove training and export feasibility

Build a small local image adapter and use a representative, labeled two-class dataset with independent train/test images. Confirm deterministic embeddings, unchanged encoder weights after training, binary and multiclass head behavior, save/reload parity, and viable CPU operation.

Prototype the full image encoder-plus-head ONNX export in this milestone. Catch unsupported operators and numerical differences before completing the interface. This is a feasibility check, not evidence of performance on arbitrary customer images.

**Exit:** the same image receives matching labels and sufficiently close probabilities from in-process Python, a reloaded artifact, and ONNX Runtime; preprocessing is covered in the comparison.

### 2. Add labeled uploads and persistent image datasets

Provide label cards with multi-image upload and thumbnails, label reassignment, removal before submission, and optional related-image grouping. Submit the complete labeled dataset through a proposed multipart `POST /api/datasets/images`; keep the existing JSON CSV upload route intact. Use a manifest keyed by upload index rather than relying on unique original filenames. Direct image upload is sufficient for the first release.

Generalize dataset lookup and validation to return either CSV previews or authenticated image previews. Persist no partial dataset after a failed upload. Validate labels, content, group counts, quotas, and split feasibility before enabling training.

Extend server-controlled dataset limits to images, proposing **20 images per Free dataset** while preserving the existing 20-record CSV limit. Count submitted examples consistently and enforce quotas at upload, validation, and new run creation. Paid cards remain previews and client input cannot change the plan.

Set independent byte, decoded-pixel, file-count, and prediction-batch limits. Establish defaults from the feasibility measurements; proposed starting bounds are 5 MiB per image, 50 MiB per request, 16 megapixels per decoded image, and 10 images per prediction batch. Apply total limits while streaming before buffering or decoding, enforce parser limits, and align proxy limits. Decode images in bounded batches to control memory.

**Exit:** a valid 10–20-image labeled dataset survives restart, and invalid files, excessive uploads, duplicate conflicts, and insufficient groups receive actionable errors.

### 3. Integrate training and evaluation into the existing worker

Dispatch the current serial worker by dataset input type. Reuse its queued run, progress, failure, recovery, report, and immutable artifact lifecycle. Report image feature extraction, validation, head fitting, and evaluation as progress phases. Keep a single application server and serial worker per workspace.

Refactor reports toward modality-neutral example counts with compatibility adapters for existing text reports. Render images in error analysis and expose class counts and small-holdout limitations. Update the library to identify text and image classifiers.

Audit explicit text-only gates, especially `Workspace.create_run()`, `web.model_folder()`, metadata's unconditional `max_tokens`, worker encoder selection, and standalone export validation. Supporting an image encoder alone will not make these paths accept image classifiers.

**Exit:** uploading images through the Builder produces a persistent classifier and a correct evaluation report; existing text runs still work.

### 4. Add playground and public API predictions

Keep `POST /v1/models/{model_id}/predict` and classifier-scoped bearer keys. Preserve JSON `{texts: [...]}` for text models. Add multipart image uploads for image models, using a repeated `images` file field and stable request indices in the response. Return label and probabilities in the saved label order, together with the existing model/request metadata; do not echo image bytes or internal paths.

Authenticate and rate-limit public requests before upload processing. Validate content type and model input type, returning clear errors for mismatches. Use a bounded multipart reader rather than the existing JSON body helper: public requests currently have a 256 KiB JSON limit. Share decoding, preprocessing, and inference between the authenticated workspace playground and public prediction route.

Expose `input_type` and applicable image size/batch limits in model metadata. Preserve existing text metadata. The current `/v1/systemone` contract is text-specific, including instructions and token accounting; initially expose the image prediction endpoint and return a clear unsupported-input response for image use of that decision route. Generated image examples should use the prediction route. An image decision contract can be designed separately if needed.

Update the rendered API reference, `reference.py` OpenAPI, and `docs/api-reference.md` together, including multipart examples in Python, JavaScript, and curl, response schemas, and errors.

**Exit:** a classifier key can predict its own model's images, is denied another model, and stops working immediately after revocation; workspace previews and public predictions agree.

### 5. Deliver complete Python and ONNX downloads

Reuse asynchronous export preparation, download buttons, and artifact-based caching. Include preprocessing code and configuration in the export cache identity so a preprocessing fix invalidates old generated archives.

- **Python:** include local encoder weights and configuration, linear head, preprocessing, standalone loader, dependencies, applicable model notices, and a working file-based prediction example.
- **ONNX:** include a graph covering image encoding, feature normalization, and classification; include preprocessing, labels, a standalone ONNX Runtime loader, dependencies, and a working example. Decoding and resizing happen in the bundled loader, not an external service.
- Image graph input is `pixel_values` with shape `[batch, 3, 224, 224]`; batch is dynamic and the preprocessing resolution is fixed. Preserve existing text exports' dynamic batch and sequence dimensions.
- Check label and probability parity over multiple batches and source images with different dimensions, orientations, and color modes. Test decoding/preprocessing parity as well as graph output.
- Run extracted bundles outside this repository with application imports unavailable and network access disabled after dependencies are installed. Include a distributable sample image with attribution so the example runs immediately.
- Never package training image contents by default. Keep original-image paths out of exported reports; mistake records can refer to example IDs. Previewing training images remains an authenticated workspace feature.

**Exit:** users can download either format and classify their own files independently of this repository and service.

### 6. Verify the complete product and document it

Add focused checks for image decoding and grouping, split isolation, frozen weights, binary and multiclass predictions, label order, persistence migrations, limits, authentication, model scope, revocation, and export parity. Use small local encoder fixtures for routine tests and a separately runnable integration check with the real cached image encoder.

Extend the production integration and browser workflows through labeled uploads, background training, evaluation, image playground, key creation, public predictions, both downloads, and restart. Run the existing Python suite, frontend checks, build, relevant production integration, and browser checks to catch text regressions.

Update getting started, evaluation, exports, hosting/resource limits, pricing, architecture, and API guides. Update public homepage copy where it currently promises only text support, without exposing foundation-model names. Keep generated weights, datasets, bundles, and browser outputs out of version control.

**Exit:** the complete image workflow and existing text workflow pass their checks; documentation distinguishes implemented functionality from future previews and deployment preparation from a publicly running service.

## Delivery order

Implement milestones 1 → 2 → 3 → 4 → 5 → 6. Prove ONNX early in milestone 1, but finish both downloadable formats before considering the requested feature complete. The first full slice should cover two labels and ten independent images; then exercise multiclass datasets and the 20-image Free boundary.

The largest uncertainties are classification quality with very few independent images, preprocessing equivalence across runtimes, ONNX conversion, and hosted memory/latency. Resolve these through the initial feasibility check and representative measurements rather than promising accuracy or training times in advance.
