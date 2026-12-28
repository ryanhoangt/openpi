# Kế hoạch triển khai RA-VLA trên π₀.₅ / LIBERO

Trạng thái: bước 1 đã commit ở `cb95f5c`, bước 2 ở `a65895e`, bước 3 ở `3d9bc55`,
bước 4 ở `493d601`, bước 5 ở `6c11cd8`, bước 6 ở `b6e95f6`, bước 7 ở `2292cad`.
Đã bổ sung recipe tối ưu kế thừa SFT LIBERO và chốt microbatch 16 sau GPU probes;
phần bổ sung này chưa stage/commit.
Xem [hướng dẫn sử dụng](../scripts/rag/README.md).

Trainer RA hiện lấy trực tiếp optimizer và LR schedule từ `pi05_libero`: peak/end
`5e-5`, warmup `10000`, decay steps `1000000`, AdamW betas `(0.9,0.95)`, epsilon
`1e-8`, weight decay `1e-10`, clipping `1.0`, seed `42`. Không tách LR groups;
EMA tắt theo giới hạn của trainer PyTorch gốc. Budget vẫn là `num_epochs` (default 3,
có thể chọn 4), không lấy 30000 steps của SFT. Microbatch chọn theo phần cứng;
default microbatch 16 / accumulation 1. Giữ optional step override và save/resume ở optimizer boundary;
recipe đầy đủ được lưu trong resume contract. Thêm allocator limit tùy chọn để
chừa VRAM cho eval (`--gpu-memory-limit-gib 58` trên H100 80 GB).

CPU checks bổ sung đối chiếu LR với Optax/OpenPI, optimizer inheritance, budget
3/4 epochs, resume exactness và mismatch schedule/betas. Regression mới nhất:
**157 pass / 6 manual skip**. GPU batch probes dùng session 71767 và cố ý thêm
một update với external negatives cho toàn microbatch để stress live-demo encoding.
Artifacts tại `data/rag/pi05_sft_probe_71767/`.
Batch 16 pass 4 optimizer updates, peak NVIDIA khoảng **46.09 GiB** (gồm lượt
external-negative stress), throughput khoảng **2.93 query/s** trong probe ngắn.
Theo lựa chọn của người dùng, dừng probe batch 24 và giữ allocation 71767.
Ba epochs với batch 16 / accumulation 1 tương ứng **32247 updates**, bốn epochs
là **42996 updates**; warmup vẫn giữ nguyên 10000 steps từ SFT.

Bước 7 bổ sung `scripts/rag/4_serve_ravla.py` và `rag/policy.py`: loader RA rõ ràng,
đọc architecture/objective/profile từ checkpoint, giữ original snapshot cho lookup,
load train-only normalization, và dùng memory held-out có cùng identity. Profile
frozen dùng cached pre-LLM prefixes sau khi kiểm tra prefix weights; full fine-tune
validate raw source metadata và encode lại demo bằng actor. Task được chọn bằng
explicit dataset/task metadata hoặc instruction khớp duy nhất sau chuẩn hóa case/
whitespace. Requests dùng train memory cần query episode ID để loại cả episode.
Output giữ API OpenPI `[horizon,7]`, có timing và debug retrieval tùy chọn;
WebSocket protocol dùng server/client sẵn có, mỗi request có prefix cache riêng.

Ngày 2026-12-28 trên CPU allocation **71774 / 4 CPU / 32 GiB RAM**, 18 tests mới
pass cho cả hai profiles, held-out memory, preprocessing/output parity, source IDs,
cache isolation và actual WebSocket round-trip + `/healthz`. Toàn bộ RAG regression:
**147 pass, 6 manual skip**. Các tests dùng native patched tiny Gemma, LeRobot
fixtures, retriever đã train và checkpoint script 3; chưa chạy checkpoint production
cho serving hoặc rollout success-rate. Đã thêm manual real-checkpoint smoke để chạy
khi có GPU. Reports: `data/rag/pi05_serving_cpu_71774/validation.json`.

Bước 6 bổ sung `scripts/rag/3_train_ravla.py` và `rag/training.py`: nối toàn bộ
data → frozen retrieval → memory → RA loss; profile `frozen_vlm` / `full_ft`,
gradient accumulation, INFO/JSONL logging và checkpoint atomic ở optimizer boundary.
Retrieval encoder luôn copy từ base gốc trước khi restore policy; full fine-tune
đọc raw demo references, encode qua policy hiện tại và giữ gradients. Checkpoint
chứa model/RA configs, optimizer/scheduler/step, Python/NumPy/Torch/CUDA và negative
sampling RNGs, norms/split và identities/hashes của các source artifacts.

Thêm 15 tests, tổng regression **129 pass / 5 manual skip**. CPU fixture xác nhận
weights và metrics (trừ timing) khớp chính xác giữa chạy 4 steps và dừng ở step 2
rồi resume cho cả hai profiles; kiểm tra thêm spawned worker → zero-worker resume,
output parity khi load checkpoint, freeze/update, live demo gradients và lỗi artifacts.
GPU CLI smoke trên H100 80 GB / session 71656 dùng base/retriever/memory/data thật:
frozen 1 step rồi resume step 2 (**12.94 GiB** peak), full fine-tune 1 step
(**33.99 GiB** peak), đều microbatch 1 / accumulation 1 và loss/gradients hữu hạn.
Artifacts tại `data/rag/pi05_training_smoke_71656/`; chưa train recipe đầy đủ hoặc
đánh giá LIBERO success rate.

Kiểm tra ngày 2026-12-27 trong `.venv-ravla`, trên H100 80 GB / 8 CPU / 64 GB RAM:
**56 tests pass**, gồm parity chính xác với `pi05_base` thật và smoke test CLI train
retriever 2 optimizer steps trên GPU. Smoke test bổ sung với 2 DataLoader workers
cũng pass. Retriever cập nhật weights; snapshot frozen, không có gradient.
Save/load và hashes của artifacts đã kiểm tra. Ruff check/format, dependency check
và lockfile check pass; đủ 5 Transformers patches được giữ nguyên. Chỉ thêm
`dtaidistance` trong dependency group `rag`, không đổi version các package cũ.
Đây là kiểm chứng pipeline trên LeRobot fixture tại thời điểm hoàn tất bước 2;
chưa đo LIBERO task success.

Đã bổ sung chuẩn bị dữ liệu thật cho script 1: `scripts/rag/0_prepare_libero.py`,
adapter hai schema OpenPI/RA-VLA và numeric-only train normalization. Fold tại
`assets/rag/gos_to_long` dùng Spatial + Object + Goal (30 tasks, 1.314 episodes,
171.996 frames) cho train; Long (10 tasks, 379 episodes, 101.469 frames) held-out.
RA-VLA action gripper được đổi `[0,1]` → `1-2*x` trước normalization để khớp
OpenPI/LIBERO inference; DTW vẫn dùng raw trajectories. Ảnh giữ hướng lưu sẵn.
Artifacts gồm split, norm stats và preparation report với source metadata hashes;
không chỉnh sửa hoặc nhân bản source dataset; phần này nằm trong commit bước 2.

Kiểm chứng phần chuẩn bị: **59 tests pass**, 2 manual tests với checkpoint không
bật trong lượt regression này. Audit độc lập đọc toàn bộ 1.693 parquet episodes:
IDs/lengths/timestamps và hashes khớp; mean/std sai khác dưới `2e-13`, quantiles
xấp xỉ của RunningStats sai khác tối đa khoảng `0.0016` so với NumPy exact quantiles.
Smoke CLI với data thật, `pi05_base`, 2 spawned workers và H100: 2 updates pass,
loss hữu hạn, retriever weights thay đổi, base frozen/không gradients; GPU peak
allocation khoảng 2.21 GiB với batch 4. Artifacts tại
`checkpoints/rag/retriever/gos_to_long_smoke`. Chưa chạy recipe 750 steps/batch 400
hay đánh giá task success. Ruff check/format và git diff check pass.

Bước 3 bổ sung `scripts/rag/2_build_memory.py`, `rag/memory.py` và
`rag/memory_building.py`: chọn support manifest theo seed/stride, build từng task
shard, lưu pre-LLM prefix/masks, normalized action chunks/masks và raw references.
Mặc định 3 demos/task, stride 4 như script gốc; train support cần ít nhất 2 demos/task
để luôn có demo khác episode cho các query thuộc support set. Lookup cosine chỉ
trong cùng `(dataset_id, task_id)`; train lookup bắt buộc truyền query episode và
loại toàn bộ frames thuộc episode đó. Load giữ keys trên CPU và chỉ đọc prefix/
actions được chọn. Có validation model/base/retriever/preprocessing/norm/split
identities, hashes, source IDs, shapes và terminal action padding.

Regression cho bước 3: **83 tests pass**, 3 manual tests không bật trong lượt này;
Ruff check/format và git diff check pass. Các tests mới bao gồm build/load round
trip, features đối chiếu encoder, cosine top-K có đáp án biết trước, task/episode
exclusion, khác prefix lengths, support selection và reuse train stats cho held-out
memory. Script-2 integration kiểm tra artifact lỗi dừng trước khi load snapshot.

Smoke test CLI bổ sung với `pi05_base` và LIBERO thật **pass trên CPU** (290 giây):
30 train tasks / 60 entries và 10 held-out tasks / 10 entries, stride 1000.
Dùng checkpoint retriever **2-step smoke** đã hoàn tất; retriever chính 750-step
vẫn đang train, chưa dùng để build full memory. Artifacts kiểm chứng nằm tại
`data/rag/gos_to_long_memory_smoke/{train,evaluation}` và `validation.json`.
Audit xác nhận hashes, task filtering, train episode exclusion, BF16 prefixes,
action masks và keys tính lại từ cached prefixes khớp chính xác cho task được
kiểm tra (`max_abs_error=0`). Chưa build recipe đầy đủ 3 demos/task, stride 4
hoặc đánh giá retrieval quality/task success.

Artifacts thực nghiệm hiện tại: retriever chính đã hoàn tất 750 steps; full memory
với 3 demos/task, stride 4 tại `data/rag/gos_to_long/{train,evaluation}` gồm
2.986 train entries và 2.045 held-out entries. Audit tất cả action chunks khớp
parquet gốc, hashes/padding/task/episode filtering pass. Đối chiếu 427 keys CPU
với GPU high/TF32 cho cosine tối thiểu 0.9999997; xem `validation.json` trong thư
mục artifacts. Đây là kiểm tra tính đúng pipeline, chưa đánh giá task success.

Bước 4 bổ sung `RAPi05` trong `rag/ravla.py`: wrapper giữ native policy, thêm
demo action projection, temporal/role/demo-segment embeddings, prefix masks và
position IDs. `context=None` dùng native loss/sampler eager; context có dạng
`DemoContextBatch` từ memory. Joint forward giữ gradient xuyên frozen VLM;
inference cache prefix một lần và dùng native denoise path không mutate cache.
Wrapper không tự freeze policy, không detach live demo prefixes. Gaussian flow
vẫn là objective/source mặc định, chưa thêm retrieved initialization/adherence.

CPU checks trên session 71637 (4 CPUs, 32 GB RAM): **14 tests mới pass**, dùng
patched Gemma thật ở kích thước nhỏ và tiny vision encoder. Bao gồm parity
no-context, BF16, masked NaN payloads, padded K, live/frozen-VLM gradients,
joint/cache parity với padding khác nhau giữa batch rows, cache immutability,
Gaussian Euler direction, serialization và LeRobot → memory → retrieval → policy.
Manual GPU test được chạy bổ sung trên session 71656, xem kết quả bên dưới.
Regression toàn bộ RAG trên session CPU này: **97 tests pass, 4 manual tests
skip**, trong 39 giây. Ruff check/format và git diff check pass. Thay đổi bước 4
chỉ gồm model adapter, tests và tài liệu; không sửa baseline model/Transformers
patches. Phần này đã commit ở `493d601`; session 71637 được giữ nguyên sau tests.

GPU smoke trên H100 80 GB / 8 CPUs / 64 GB RAM, session 71656: **1 test pass**
với `pi05_base`, context lấy từ full train memory, batch 1 / K=1 / prefix 1.946 tokens.
Forward/backward cho gradients hữu hạn và khác 0 ở action projection, temporal,
role và demo-segment embeddings; VLM frozen không có gradients. No-context
sampling khớp baseline chính xác; KV cache giữ nguyên cả length và values qua
nhiều denoise calls; context sampling hữu hạn. Peak allocated VRAM ~14,61 GiB.

Đã đối chiếu sai số số học full/cached: BF16 normalized RMSE 0,643% với demo
và 0,624% với baseline native (max abs lần lượt 0,0592 / 0,0392). FP32 oracle
khớp với max abs 9,78e-6. Vì BF16 có drift ngay ở baseline do hai đường attention
dùng GEMM shapes khác nhau, test BF16 dùng normalized RMSE <1% cùng baseline
control; FP32 kiểm tra chặt `atol=rtol=1e-4`. Không thay đổi model runtime để
vượt test. Artifacts tại `data/rag/pi05_prefix_smoke_71656/`; query observations
synthetic, demo context/weights thật; chưa đánh giá policy quality/task success.
Allocation 71656 của người dùng được giữ nguyên sau test.

Bước 5 bổ sung `rag/objectives.py`: `compute_ra_loss`, `sample_ra_actions`,
masked retrieved-action mean/source, negative-context sampler và config ablations.
Thời gian theo native pi0.5: `x_t=t*b+(1-t)*a`, target `b-a`, sampler đi 1→0.
Mean chỉ tính các demo entries hợp lệ; query entries không có demo coverage dùng
Gaussian fallback, invalid target entries về 0. Relevant/irrelevant branches
chia sẻ current prefix được preprocess/encode một lần, state, x_t, time và target.
Thêm `condition_prefix` để gắn context riêng mà không encode lại current query.
Hinge giữ gradient cả hai MSE branches; tính MSE per-example trên valid entries.
Negative sampler ưu tiên task khác và giữ nguyên pairing obs/actions/masks/refs;
batch singleton/duplicate cần negative pool/context rõ ràng. Default margin 0.01,
weight 0.1 theo script 3 RA-VLA gốc; margin cần kiểm chứng theo scale pi0.5.

Kiểm chứng bước 5: **17 tests mới pass**; full CPU regression **114 pass, 5 manual
skip** (36,9 giây). GPU smoke **1 pass** trên 71656, H10080: pi05_base + retriever
750-step + full train memory + 2 real LIBERO queries, finite backward và sampler.
Relevant/irrelevant gradient coefficients đúng; frozen VLM không gradients;
sampler bắt đầu đúng source train (max error 0). Peak allocated VRAM 37,08 GiB
cho batch 2 với cả hai graphs. Test dùng margin 100 để ép hinge active cho kiểm
tra gradient; default vẫn 0.01. Reports tại `data/rag/pi05_objectives_smoke_71656`.
Chưa có RA policy training/evaluation hay script 3; đây là unit objective/source.
Ruff check/format, diff check pass; chưa stage/commit, giữ nguyên allocation user.

## Phạm vi và giả định cho bản đầu

- Framework: PyTorch, dùng implementation π₀.₅ hiện có trong OpenPI.
- Conditioning: ghép demonstration embeddings vào prefix; giữ action expert và attention gốc, chưa thêm cross-attention riêng.
- Prefix: `[demo image tokens | demo text tokens | demo action tokens | current image tokens | current text tokens]`.
- Image/text embeddings dùng SigLIP và embedding table của PaliGemma. Demo action đã normalize, pad lên 32 chiều, được chiếu sang 2048 chiều; thêm temporal và segment/role embeddings học được.
- Freeze policy backbone là **lựa chọn đề xuất theo RA-VLA, chưa chốt**, không phải mặc định của `pi05_libero`. Phần triển khai cache chi tiết bên dưới đang mô tả profile freeze toàn bộ SigLIP/PaliGemma, train action expert, action/time projections và các embeddings/projections mới. Retriever được train riêng rồi freeze trong giai đoạn train policy.
- Khởi đầu với K=1, action horizon=10, 7 chiều action LIBERO hợp lệ. Giữ lựa chọn state conditioning của baseline; không thêm một đường state mới trong thí nghiệm đầu.
- Prefix dùng attention hai chiều giữa các token hợp lệ; noisy action suffix đọc prefix và suffix, prefix không đọc suffix. Đây là input-level adaptation của RA-VLA, khác pairwise grounding theo layer trong GR00T.
- Memory bản đầu cache image/text embeddings **trước LLM**, masks và normalized actions. Không dùng lại Eagle features hoặc retriever weights của GR00T.
- Khi action encoder còn học, gradient phải đi xuyên frozen PaliGemma về encoder; không đặt `no_grad()` hoặc detach trên toàn prefix. Chỉ feature extraction từ ảnh/chữ gốc được cache/detach.
- Đánh giá đầu tiên trên một split leave-one-suite-out. Base checkpoint, preprocessing và norm stats phải được ghi rõ; không dùng released `pi05_libero` đã fine-tune trên task đánh giá để đưa ra kết luận held-out. Cần kiểm tra riêng provenance dữ liệu pretraining của base checkpoint.

### Phân biệt mặc định fine-tune và snapshot dùng cho retrieval

Đã đối chiếu config/trainer của hai repo:

- OpenPI `pi05_libero`: không override `TrainConfig.freeze_filter`, mặc định là `nnx.Nothing`; JAX trainer cập nhật tất cả parameters. PyTorch trainer cũng không freeze backbone và đưa `model.parameters()` vào AdamW. SigLIP, PaliGemma và action expert đều được train.
- GR00T-N1.5: `from_pretrained()` mặc định `tune_visual=False`, `tune_llm=False`, `tune_projector=True`, `tune_diffusion_model=True`; RA-VLA dùng đường load này. Backbone frozen và action head được train.
- `train=False`/`eval()` điều khiển hành vi forward, không tự freeze weights. Freeze cần loại parameters khỏi cập nhật; trong PyTorch dùng `requires_grad_(False)` và optimizer phù hợp.
- Bước data/encoding đầu tiên chỉ cần cung cấp snapshot cố định cho train retriever/build retrieval keys; không được suy ra rằng policy ở script 3 bắt buộc phải freeze cùng snapshot đó.
- Nếu chọn full fine-tune policy như baseline π₀.₅, retrieval nên dùng encoder snapshot riêng cố định. Policy phải encode lại ảnh/text của demos được retrieve bằng weights hiện tại; memory cần giữ raw observations hoặc references tới chúng. Không reuse pre-LLM embeddings của snapshot cho policy vision/text encoder đang thay đổi. Cần điều chỉnh commits 3/6 cho profile này trước khi triển khai.

## Giữ cách chia script của RA-VLA gốc

Nguồn tham khảo:

- `../Isaac-GR00T-RA-VLA/gr00t/rag/{data,retriever,utils,ravla,policy}.py`
- `../Isaac-GR00T-RA-VLA/scripts/rag/{1_train_retriever,2_build_memory,3_train_ravla,4_serve_ravla}.py`
- README của bản code tác giả: `../Isaac-GR00T-RA-VLA/ra-vla-official-assets/ravla_code/ravla_code_no_model/README.md`.
- Paper: https://arxiv.org/html/2608.25585v2, đặc biệt Sections 4.1–4.3.

Giữ bốn entry point tương ứng trong OpenPI:

```text
scripts/rag/
  0_prepare_libero.py
  1_train_retriever.py
  2_build_memory.py
  3_train_ravla.py
  4_serve_ravla.py
  5_eval_libero.py        # wrapper evaluation thêm cho OpenPI
  README.md

src/openpi/rag/
  data.py                # samples, split manifests, metadata, context batches
  encoding.py            # frozen image/text embedding extraction
  alignment.py           # raw action DTW và sampler [anchors, positives]
  retriever.py           # DTW-aligned contrastive retriever
  retriever_training.py  # training workflow dùng bởi script 1
  memory.py              # memory format, task-scoped lookup, validation
  memory_building.py     # support selection/extraction workflow dùng bởi script 2
  ravla.py               # π₀.₅ prefix-conditioned model và objective
  training.py            # training/checkpoint helpers dùng bởi script 3
  policy.py              # policy loading, retrieval và inference
```

Chỉ tạo module khi commit tương ứng thực sự dùng nó. Script là CLI mỏng; logic kiểm thử được nằm trong package. Mỗi commit kèm tests và cập nhật hướng dẫn liên quan, không gom tất cả tests/docs vào cuối.

## Kiểm tra trước khi triển khai

Xác nhận checkpoint conversion, transformers patches và một lần inference π₀.₅ PyTorch baseline. Lưu checkpoint ID, config, precision, norm stats và preprocessing dùng cho đối chiếu. Đây là kiểm tra nền tảng; chỉ tạo commit sửa baseline nếu phát hiện lỗi thực tế.

## Commit 1 — Data và encoding dùng chung

**Commit:** `feat(rag): add LIBERO data contracts and frozen pi05 encoding`

- Thêm wrapper LeRobot trả observation/action cùng `task_id`, `episode_id`, `frame_id`; không để metadata mất qua `Observation.from_dict()`.
- Định nghĩa split manifest và API context batch chứa embeddings, masks, actions, valid-action mask và source IDs.
- Dùng transforms/normalization OpenPI; fit norm stats trên dữ liệu train, lưu lại để dùng cho cả demo buffer và evaluation.
- Tách API lấy image/text embeddings từ π₀.₅; dùng cùng scaling và image masks như `embed_prefix()` hiện tại. Không gắn trainable role embeddings vào feature cache này.
- Cache extraction dùng eval preprocessing xác định; raw observation dùng cho train có thể được augment riêng.

**Đầu ra:** samples có nguồn gốc rõ ràng và encoder có thể dùng độc lập bởi retriever/memory.

**Kiểm chứng:** wrapper giữ đúng alignment observation/action và IDs; split không lẫn task/episode; normalization round-trip trên 7 chiều; masks bỏ camera/token padding; embeddings khớp đường baseline trong điều kiện xác định.

## Commit 2 — Script 1: train retriever

**Commit:** `feat(rag): implement action-aware retriever training`

- Tham khảo `AlignedFramesBatchSampler`, `get_aligned_frame_ids` và `RetrieverWrapperWithHead` của RA-VLA.
- Tạo positive pairs bằng DTW trên action trajectories của hai episode khác nhau cùng task; không cần future actions lúc inference.
- Retriever: projection 2048→512, hai transformer encoder layers, masked mean pooling, L2 normalization và contrastive loss.
- Thêm `scripts/rag/1_train_retriever.py`; train retriever riêng, giữ base π₀.₅ frozen.
- Lưu retriever weights/config, base checkpoint identity, preprocessing/norm identity, split manifest và training metrics.

**Đầu ra:** retriever checkpoint có thể load lại để embed query và demo.

**Kiểm chứng:** DTW alignment trên trajectories có đáp án biết trước; positive indices và self-mask đúng; padding không ảnh hưởng pooling; retriever weights thay đổi sau update trong khi base weights không đổi/không có gradient; save/load cho cùng embeddings ở eval.

## Commit 3 — Script 2: build memory và retrieval

**Commit:** `feat(rag): build versioned demonstration memory`

- Thêm `scripts/rag/2_build_memory.py` và API memory save/load/top-K.
- Giữ task-scoped retrieval như `memory[task]` của RA-VLA gốc.
- Cho phép chọn explicit demo episode IDs; mặc định recipe ban đầu là 3 demo/task, frame stride 4. Ghi các IDs đã chọn vào manifest.
- Mỗi entry lưu retrieval key, pre-LLM image/text embeddings, token masks, normalized action chunk `[10,32]`, valid-action mask và source IDs.
- Lưu schema version, checkpoint/retriever/preprocessing/norm identities và horizon. Từ chối artifact không tương thích.
- Khi train policy, loại entries cùng episode với query; nếu không còn candidate, báo lỗi rõ để sửa sampling/buffer. Memory test được xây riêng từ demos hỗ trợ của held-out tasks, không fit lại norm stats.

**Đầu ra:** memory artifact và API retrieval dùng được độc lập, chưa cần model RA.

**Kiểm chứng:** save/load round-trip; cosine top-K trên keys biết trước; không lấy nhầm task hoặc episode bị loại; normalized action/masks đúng; validation phát hiện mismatch horizon/feature provenance.

## Commit 4 — Model π₀.₅ đọc demo prefix

**Commit:** `feat(rag): condition pi05 on demonstration prefix embeddings`

- Thêm model RA trong `rag/ravla.py`, nhận context batch trực tiếp; chưa bắt model phụ thuộc retriever hoặc memory.
- Thêm demo action projection 32→2048, temporal embeddings và role/segment embeddings; ghép demo với current prefix.
- Xây valid-token masks, prefix/suffix attention masks và position IDs nhất quán giữa full forward và cached inference. Không áp dụng giới hạn token của prompt để cắt mất toàn bộ demo prefix.
- Dùng prefix mở rộng trong cả training forward và `sample_actions()`/`denoise_step()`. Cache prefix K/V một lần cho mỗi query, giữ cache nguyên vẹn trong các bước flow.
- Có đường `context=None` tương đương model gốc; trong commit này dùng Gaussian initialization và flow-matching loss thông thường để cô lập thay đổi conditioning.
- Chỉ cache image/text extraction; giữ autograd xuyên frozen LLM tới trainable demo embeddings.

**Đầu ra:** model có thể train/infer với context tensor đã chuẩn bị sẵn.

**Kiểm chứng:** no-context parity với cùng weights/noise ở eval; demo padding bị mask; action projection nhận gradient trong khi VLM không nhận gradient; full forward và cached action expert cho output khớp ở cùng `x_t,t`; K/V cache không tăng qua flow steps. Dùng model nhỏ cho checks tự động và một smoke check với checkpoint thật khi có GPU.

## Commit 5 — Objective và initialization của RA-VLA

**Commit:** `feat(rag): add retrieved-action flow initialization and adherence loss`

- Mean retrieved action làm source `b`; giữ quy ước thời gian π₀.₅: `x_t=t*b+(1-t)*a`, target velocity `b-a`, sampler đi từ t=1 về t=0.
- Relevant/irrelevant forwards dùng cùng current prefix, `x_t`, timestep, source prior và target; tráo toàn bộ demo context, giữ pairing demo observation/action.
- Negative sampler tạo context khác, ưu tiên task khác trong batch; không âm thầm dùng chính sample khi batch size 1. Nếu batch không đủ negatives hợp lệ, báo cấu hình không hợp lệ hoặc dùng negative pool được chỉ định rõ.
- Tính per-example MSE trên valid action/time positions; loss `L_rel + lambda*relu(margin + L_rel - L_irrel)`. Giữ gradient của cả hai nhánh như objective gốc.
- Cung cấp các cờ độc lập cho prefix conditioning, retrieved initialization và adherence; log MSE/margin riêng. Giá trị margin cần kiểm chứng lại theo normalization/loss scale của π₀.₅.

**Đầu ra:** model RA có objective và sampler hoàn chỉnh, có thể kiểm thử mà chưa chạy training pipeline dài.

**Kiểm chứng:** endpoints của interpolation và dấu Euler; cùng source/timestep giữa hai nhánh; margin bằng zero khi thỏa điều kiện; invalid/padded dimensions không làm loãng loss; finite gradients; đổi negative context không đổi current input hoặc source prior.

## Commit 6 — Script 3: train RA policy

**Commit:** `feat(rag): add end-to-end RA pi05 training`

- Thêm `scripts/rag/3_train_ravla.py`, nối data → frozen retriever → memory → RA model.
- Reuse thành phần phù hợp từ OpenPI trainer; dùng model factory RA rõ ràng thay vì đường khởi tạo `PI0Pytorch` hard-code hiện tại.
- Áp dụng freeze bằng PyTorch `requires_grad`; optimizer chỉ nhận trainable parameters. Không giả định JAX freeze filters sẽ tự áp dụng cho trainer này.
- Chia sẻ preprocessing/current embeddings giữa relevant và irrelevant passes, tránh chạy random image augmentation khác nhau cho hai nhánh.
- Lưu model/RA config, optimizer/step và trạng thái RNG/sampling cần thiết để resume, norm stats, split manifest, retriever/memory identities. Memory lớn có thể được tham chiếu bằng path/hash thay vì copy vào mỗi checkpoint.
- Log total/MSE/margin loss, grad norms, trainable parameter counts và retrieval IDs cần cho debug. Chạy eager trước; compile là tối ưu sau khi đúng hành vi.

**Đầu ra:** checkpoint RA tự mô tả, đủ để resume và để script 4 load đúng kiến trúc.

**Kiểm chứng:** chạy một số optimizer steps với fixture nhỏ; frozen weights không đổi, new/action weights đổi; save/load giữ output xác định; resume không mất optimizer/global step và được kiểm tra trong setting xác định. Chạy GPU smoke train ngắn trước training thực.

## Commit 7 — Script 4: serve RA policy

**Commit:** `feat(rag): serve retrieval-augmented pi05 policies`

- Thêm `scripts/rag/4_serve_ravla.py` và `rag/policy.py`, giữ ý nghĩa các flags `retriever-path`, `memory-path`, `checkpoint-path`, `k`, `denoising-steps` của script gốc.
- Dùng WebSocket server/client sẵn có của OpenPI; không mang ZeroMQ protocol của GR00T sang.
- Load đúng RA model/config, transforms/norms và artifact identities trước khi nhận request. Không chỉ nhận diện `model.safetensors` rồi khởi tạo vanilla model.
- Mỗi request thực hiện normalize/encode → retrieve theo task → ghép prefix → sample từ retrieved actions → unnormalize/cắt 7 chiều. Lookup task lấy từ metadata/instruction rõ ràng, không dựa vào parsing template Eagle.
- Giữ API `infer(observation)["actions"]` có shape `[10,7]`; debug retrieval/timing qua logs hoặc metadata tùy chọn.

**Đầu ra:** LIBERO client hiện có gọi được model RA qua server.

**Kiểm chứng:** local policy và WebSocket round-trip khớp ở chế độ xác định; normalization/output dimensions đúng; source task/IDs đúng; requests liên tiếp không làm lẫn prefix cache; mismatch artifacts được phát hiện khi load.

## Commit 8 — Evaluation và ablations

**Commit:** `feat(rag): add held-out LIBERO evaluation and ablations`

- Thêm `scripts/rag/5_eval_libero.py` như wrapper cho evaluator LIBERO hiện có, tương ứng bước evaluation riêng sau script 4 của tác giả.
- Ghi đầy đủ train suites, held-out suite, support demo IDs, seed, K, horizon, flow steps và replan steps; lưu success counts/rates, latency breakdown và videos.
- Train/eval các variants từ cùng base initialization và cùng split/budget: vanilla; retrieved initialization only; prefix context với Gaussian initialization; prefix+retrieved initialization; bản đầy đủ có adherence.
- Probe correct vs shuffled context trên cùng checkpoint; giữ source prior cố định khi cần đo riêng tác động của context conditioning. Probe này không thay thế success-rate evaluation.
- Triển khai một fold trước, sau đó chạy các fold còn lại. Test demos được thêm vào memory mà không update retriever/policy weights.
- README mô tả lệnh cho cả chuỗi 1→2→3→4→5 và nơi lưu artifacts.

**Đầu ra:** kết quả có thể đối chiếu giữa variants và truy ngược dữ liệu/checkpoint.

**Kiểm chứng:** launcher/manifest checks bằng fixtures; rollout ngắn trên task thực để xác nhận pipeline; chỉ sau đó chạy nhiều trials/seeds. Không diễn giải một smoke rollout như bằng chứng về hiệu quả method.

## Dependency và tối ưu sau bản đầu

```text
1 → 2 → 3
1 → 4 → 5
3 + 5 → 6 → 7 → 8
```

Thứ tự commit vẫn là 1–8 để review tuần tự. Mỗi commit có unit checks cho logic mới và API/artifact dùng được, không để placeholder implementation chờ commit sau.

Các thay đổi sau đây là các commit/thí nghiệm riêng, không gộp vào bản đầu:

- Block-independent prefix masks để encode/cache từng demo riêng; đây là thay đổi attention semantics, cần train/evaluate lại.
- Layer-wise retrieved KV selection hoặc cross-attention riêng để gần pairwise grounding của RA-VLA hơn.
- K>1, horizon 16, retrieval toàn buffer thay cho task-scoped lookup.
- `torch.compile`, projection caching, CPU/GPU memory staging và distributed training.

Không đưa ra cam kết latency giống RA-VLA gốc: full prefix concatenation làm chiều dài LLM input tăng theo số demo. Cần đo hiệu quả và chi phí của bản đầu trước khi chọn tối ưu tiếp.
