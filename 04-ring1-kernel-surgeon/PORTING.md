# Ring -1 Kernel Surgeon — Intel VMX 移植メモ（Stage 1）

目的： `alesha-pro/llm.asm` の `04-ring1-kernel-surgeon`（AMD SVM 専用）を、
Intel VMX で動くように移植する。対象機は laptop（Intel Core i5-8350U、
VT-x＋EPT、4コア8スレッド、RAM 8GB）。

Stage 1 の範囲（元の ARCHITECTURE.md の Stage 1 定義どおり）：
- LLM なし。決定的な命令長デコード＋NOP スレッドで Ring 0 の致命的例外
  （#PF NULL deref、#UD ud2）を横取りし、Linux を再起動なしで生存させる。
- 検証は QEMU/KVM のネスト VMX（`-cpu host`）の中で行う。ホスト OS は触らない。

元のツリー（~/workspace/llm-asm/）は読み取り専用。移植コードはこのフォルダに
新規ファイルとして書き、流用ファイルはビルド時に元ツリーを参照する。

## SVM → VMX 対応表

| 元（SVM） | 移植先（VMX） | 備考 |
|---|---|---|
| VMCB（メモリ上の構造体） | VMCS（VMREAD/VMWRITE 命令でアクセス） | `hv/vmx.h` にフィールドエンコーディングを定義 |
| `svm_asm.asm`：CLGI→VMSAVE→VMLOAD→VMRUN ループ | VMXON→VMCS 設定→VMLAUNCH/VMRESUME、VM-exit 用 asm スタブ | GPR は VMCS に無いので自前で退避（元の GuestRegs と同じ形） |
| EFER.SVME 有効化、VM_HSAVE_PA | IA32_FEATURE_CONTROL 確認、CR0/CR4 固定ビット調整、VMXON 領域 | CPUID.1:ECX[5]（VMX）で判定 |
| NPT（`npt.c`、P\|W\|U=0x07） | EPT（R=1,W=2,X=4、MT はビット3-5） | 「隠し」は R/W/X 全落とし。MMIO 域は UC 指定に注意 |
| intercept ビット（例外） | VMCS exception bitmap | #UD(6), #DF(8), #PF(14) を立てる |
| MSRPM（EFER のみ intercept） | VMCS MSR bitmap（read/write 各 4KB） | IA32_EFER (0xC0000080) のビットだけ立てる |
| exitcode（0x4E=#PF 等） | VM-exit reason（0=例外/NMI）＋ interruption info | ベクタ・エラーコードは VM-exit interruption information、CR2 は exit qualification |
| eventinj（例外再注入） | VM-entry interruption information | CPL!=0 の #PF/#UD はそのまま再注入（元の fast-path と同じ判断） |
| CPUID で SVM ビットを隠す | CPUID.1:ECX[5]（VMX）を落とす | leaf 0x40000000 の "Ring1Surgeon" 告知はそのまま流用可 |
| VMMCALL (0x81) | VMCALL（exit reason 18） | "SURG" 診断ハイパーコールはそのまま |
| guest_asid / TLB 制御 | VPID=1、INVEPT/INVVPID | Stage 1 では VPID なしでも可。まず単純に |
| g_pat | VMCS の guest IA32_PAT | 値は元の 0x0007040600070406 をそのまま |

## そのまま流用するファイル（元ツリー）

- `hv/boot.asm`（Multiboot2→ロングモード。ホスト側ページテーブルは流用可）
- `hv/linux_boot.c`（bzImage 直接ブート、boot_params 構築）
- `hv/fb.c` / `hv/serial.c`（HUD・シリアル）
- `hv/x86_decode.c`（命令長デコーダ）
- `guest/crash_mod/`（/proc/surgeon_crash。ただし下記のゲスト側の罠あり）

流用できなかったもの（2026-12-01、手順5で判明・訂正）：
- `hv/surgeon.c` は ARCHITECTURE.md が言う `surgeon_decide_patch` を
  含まない。実物は Stage 3 の LLM パイプラインで、VMCB 前提＋
  llm_engine＋SMP＋XSAVE に直結し、モデル無しでは全件 HALT_FOR_DUMP に
  なる。そのため Stage 1 の決定的サージェンは `hv/surgeon_vmx.c` として
  新規実装した（判断表は同ファイル冒頭と手順5の記録を参照）。

ゲスト側の罠（手順6の前に要対応）：
- crash_mod は AMD の **VMMCALL** 命令でハイパーコールを撃つ。Intel では
  VMCALL でないと VM-exit reason 18 にならないため、検証用ゲストでは
  モジュール側を VMCALL 版に差し替える必要がある（CPUID の
  "Ring1Surgeon" 告知確認はそのまま使える）。
- メモリマップ設計（0x200000..0x3FFFFF を E820 RESERVED＋第2レベルで隠す）

## 新規に書くファイル

1. `hv/vmx.h` — VMCS フィールド定義、VMX MSR、EPT エントリ型（済）
2. `hv/vmx.c` — VMX 有効化、VMCS 初期化（guest/host state、制御フィールド）、
   VM-exit ディスパッチ（CPUID/MSR/例外/VMCALL）（済）
3. `hv/vmx_asm.asm` — VMLAUNCH/VMRESUME スタブ、VM-exit エントリ
   （GPR 退避→C ハンドラ→復帰）（済）
4. `hv/ept.c` — EPT 構築（0..4GiB 1:1、HV 領域は不許可、FB/MMIO は UC）（済。
   中間エントリにも R/W/X が要る、葉にメモリ種別を持つ、戻り値は EPTP、
   という NPT との差分を反映。ゲスト側ページテーブル読みは npt.c と同一）
5. `hv/main_vmx.c` — `hv/main.c` の差し替え（済。SVM 有効化部を VMX に置換し、
   SMP 初期化と LLM 初期化を落とした Stage 1 版。`hv_main` を提供するので
   元の `main.o` とは排他）
6. `Makefile.vmx` — VMX 側の配線（済。元 Makefile と同フラグで
   `build/surgeon-vmx.elf` を作る。`svm_asm.o` は汎用ヘルパ
   （read_msr/write_msr/cpuid_raw/flush_host_tlb）用に残し、svm_vmrun は
   デッドコード。npt/smp/llm_engine/surgeon は外してある）

実装メモ（vmx.c / vmx_asm.asm）：
- GPR は VMCS に無いので、VM-exit スタブが出口スタック上に VmxFrame
  （GuestRegs＋rax）を組む。rax は SVM では VMCB 内だったものの受け皿。
- MSR ビットマップは 4KiB 1枚（read-low/read-high/write-low/write-high）。
  EFER は high 域 index 0x80。
- #PF の CR2 は VMCS にフィールドが無い。出口 qualification の値を
  実 CR2 へ書いてから再注入する（KVM と同じやり方）。
- EFER 書き込み時は LMA を立て直す（SVM で SVME を保持したのと同じ理由）。
- CPL は SS のアクセス権 DPL から読む。
- CPL0 フォルトは手順5で surgeon_vmx.c へ接続済み。vmx.c 側が VMCS から
  VmxFaultInfo を組み立てて渡し、surgeon 側は VMREAD を触らない。

## laptop 制約

- RAM 8GB：Stage 1 の 2GiB ゲスト構成は収まる。Stage 2/3（LLM、6-8GiB
  ゲスト＋2GiB モデル）は対象外。
- コア数：Stage 1 は BSP のみで足りる（SMP ワーカープールは Stage 2 の話）。
- QEMU は `-cpu host` で VT-x/EPT をそのまま渡す。kvm_intel の nested は
  近年のカーネルでは既定で有効なことが多い（要確認： 
  /sys/module/kvm_intel/parameters/nested）。

ビルド確認メモ（main_vmx.c＋Makefile.vmx、2026-12-01）：
- 初回ビルドで `ept.c` の `ept_invalidate` がアセンブルエラー
  （invept のオペランド順）。AT&T 形式ではメモリ側が先
  （`invept %0, %1` ＝ m(desc), r(type)）が正しく、修正済み。
- 修正後に `make -f Makefile.vmx hv-vmx` が完走：`surgeon-vmx.elf`
  37KiB、エントリ 0x200040、警告は上流 `svm_asm.o` の
  .note.GNU-stack 欠落のみ（vmx_asm.asm 側は注記セクションを追加済み）。
- ビルドはコンパイル／リンクの確認まで。ELF の実行（QEMU 起動）は
  手順6で、清涼の明示の合図が出てから行う。

## 手順

1. [済] 設計メモ＋vmx.h
2. [済] vmx_asm.asm＋vmx.c（VMXON→VMCS→VMLAUNCH と VM-exit ループ）
3. [済] ept.c（NPT の置き換え。隠し領域の実地確認は起動時に）
4. [済] main_vmx.c＋Makefile.vmx＋初回ビルド確認（surgeon-vmx.elf 生成）
5. [済] 例外横取り＋Stage 1 パッチ（`hv/surgeon_vmx.c` 新規実装し
   vmx.c から接続。VMCALL の SURG／SURH／SURI も実接続に切替）
   決定的判断表（LLM なし）：
   - #PF → 命令長ぶんの NOP スレッド
   - #UD → ud2（0F 0B）のときだけ NOP スレッド、それ以外は Linux へ
   - #DE → DIV/IDIV（F6/F7 の /6・/7）のときだけ `31 C0`（xor eax,eax）
     ＋残り NOP。素の NOP では商レジスタに分子が残り、crash_mod の
     契約（quotient=0）と合わないため
   - extable ヒント付き → Linux の fixup へ委譲。futex プローブ
     （ヒント無し・CR2=0・F0/3E 0F B1）は元の surgeon.c と同じく素通し
   - パッチは書き込み後に読み戻して照合し、不一致ならゲストを止める
   - ビルド確認済み（2026-12-01）：`make -f Makefile.vmx hv-vmx` 完走、
     surgeon-vmx.elf 41KiB（surgeon 接続前は 37KiB）、警告は上流
     svm_asm.o 由来の1件のみ。実行（QEMU）はまだしていない
6. QEMU ネスト VMX で Stage 1 検証（準備済み、実行は laptop で）：
   - `guest/crash_mod_vmx/`（surgeon_crash_vmx.c＋Makefile）：
     上流モジュールと差分は VMMCALL→VMCALL の3箇所と関数名・
     表示ラベルのみ（diff で確認済み。vmcall=0F 01 C1 の
     エンコーディングも実地確認）。CPUID ブランド照合は VMX 側も
     同じ "Ring1Surgeon" を返すため無変更で通る。専用ディレクトリ
     なのは、kbuild がモジュール側の `Makefile` という名前の
     ファイルしか読まず、上流モジュールと同居させると VMMCALL 版を
     静かにビルドしてしまうため。Ubuntu 5.15.0-185-generic の
     headers でビルド成功済み（vermagic 一致を確認）。
   - `scripts/build_verify_bundle_vmx.sh`：surgeon-vmx.elf＋
     VMCALL 版 .ko 入り initramfs＋対象 vmlinuz から検証 ISO
     （build/ring1-surgeon-vmx.iso）を構築。mkiso.sh は流用。
   - `scripts/verify_stage1_vmx.py`：`-cpu host`、マーカーは本移植の
     実出力に合わせた（起動バナーは initramfs の実文字列
     "LINUX 5.15 GUEST"。上流 verify の期待文字列は現行 initramfs の
     どこにも無い＝上流側も陳腐化している）。#DE の quotient=0
     チェックと heals=3 の最終確認を追加。
   - 対象カーネルは用意済み：Ubuntu 5.15.0-185.195 の
     linux-image-unsigned（vmlinuz）と linux-headers を deb から
     展開し、.ko のビルドまで完了。残りは ISO 構築と QEMU 実行を
     laptop で行うこと。laptop へは直接 SSH が塞がれており、
     スマホ踏み台（tailnet 経由）の接続承認待ちが現在の関門。

## Stage 2 訓練システム（training-vmx/、2026-12-01 追加）

Stage 1 の先の話として、軽量 LLM をクラウドで訓練する一式を用意した
（詳細は `training-vmx/README.md`）。方針はハイブリッド：決定的
surgeon を正とし、判断表に無い未知フォルトだけ LLM に相談、提案
パッチは検証器が許可した型だけ通す。

- ベースは MiniCPM5-1B（Q4_K_M で約0.7GiB、laptop の 8GB に
  ゲスト 2GiB と合わせて収まる見込み）。llm_engine が寸法を
  ヘッダから読む作り＋BPE の前提が同系統で揃うため。
- 上流パイプライン（DeepSeek 教師＋KVM 検証フィルタ→LoRA SFT→
  LoRA GRPO→eval→GGUF→.r1m）を流用し、差分はモデル 1B 化・
  GPU 1枚化・出力名のみ。config は `training-vmx/configs/`。
- 実行基盤の条件は GPU より先に **/dev/kvm**（検証器が
  `accel=kvm` ベタ書き）。Oracle はネスト可シェイプかベアメタル、
  Akamai はネスト非対応のため SFT まで。setup_instance.sh の
  先頭ゲートで判定する。
- 未実行。2026-12-02、クラウドは Oracle (OCI) に決定（清涼）。
  最小構成 VM.GPU.A10.1 を短時間借りて /dev/kvm ゲート確認から
  始める。手順は training-vmx/OCI-RUNBOOK.md。課金が発生する
  手前で清涼の確認を取る。Akamai は SFT のみの代替として記録。
  ハイパーバイザ側の LLM 統合（llm_engine の VMX 接続、EPT への
  モデルアリーナ追加）は手順6の後。
  （追記 2026-12-14：HV統合は実装済み。末尾「Stage 2 HV統合」節。）

## 手順6 完了（2026-12-01 深夜、laptop 上の nested KVM で検証通過）

`[VERIFY-VMX] ALL STAGE 1 VMX CHECKS PASSED!` — 全マーカー合格：
ゲスト起動、VMCALL ステータス（sig=0x4f4b5f52494e4731、heals=0）、
#PF/#UD/#DE の迎撃と生存（INTERCEPT #1〜#3、#DE は quotient=0）、
最終 heals=3、ゲスト生存（ALIVE_UPTIME）。Stage 1 の VMX 移植は
これで実証完了。

通過までに潰した実バグ（すべて files/ 側に反映済み）：
- surgeon_vmx.c の構造体代入が memcpy を呼び freestanding 環境で
  リンク失敗 → hv_memcpy に置換。
- 例外ビットマップに #DE（bit 0）が無かった（上流 VMCB は迎撃する）。
- ゲスト CR4 は VMXE を立てて VMLAUNCH（FIXED0=0x2000）。
- 非制限ゲスト（unrestricted guest）有効化。あわせて CR0 は
  ET/NE、CR4 は VMXE をホスト所有マスク＋CR アクセス exit の
  エミュレーションで処理し、sync_guest_mode() で LMA と
  IA-32e モードゲスト bit を実状態に追随させる。
- proc2 に INVPCID / RDTSCP / XSAVES-XRSTORS を追加。XSETBV exit
  ハンドラ新設（XCR0 検証＋物理 xsetbv）。HV 自身の CR4 に
  OSXSAVE 等が無くハンドラ内 xsetbv が root で落ちてリセット
  ループした件も修正（vmx_run_guest で XSAVE 系 bit を立てる）。
- この nested 環境のイベント注入の実測仕様：#PF の exit は
  type=3 で報告され、再注入も type=3＋エラーコード bit 必須
  （type=2 や bit 落としは VM entry error 7）。#BP（int3）の
  再注入は software exception（type=5）＋VM-entry instruction
  length が必要（reinject_software_exception() を新設）。

検証環境まわりの2件（HV 本体のバグではない）：
- **DMI 不在と pm_check_save_msr**：OVMF+multiboot2 経由の起動では
  ゲストに DMI テーブルが見えない（"DMI not present or invalid."）。
  linux_boot.c が MB2 の EFI systab タグ（type 7）を拾わず
  boot_params の efi_info を埋めないためで、OVMF はレガシー
  F セグメントに SMBIOS アンカーを置かない。SeaBIOS の対照起動
  では DMI が見え、無事だった。この状態で device_initcall の
  pm_check_save_msr（中身は dmi_check_system のみ）を実行すると
  ゲストが triple fault で無言リセットする（initcall_blacklist で
  特定。理由の最終メカニズムは未確定）。当面の対処としてゲスト
  cmdline に `initcall_blacklist=pm_check_save_msr` を入れた
  （linux_boot.c はこれにより移植側の改変ファイルになった）。
  DMI 欠落自体の恒常対策（EFI 情報の伝播）は今後の課題。
- **initramfs の busybox は静的リンク必須**：Guix の busybox は
  動的リンク（INTERP がストアの ld.so）で、initramfs 内に
  ローダが無く /init が ENOENT で落ちる（対照起動でも再現）。
  laptop 側で Ubuntu の busybox-static（1.30.1-7ubuntu3）を
  取得し、build_initramfs.sh のコピー元を差し替えて解決
  （laptop ローカルの適応。正本スクリプト側は未変更）。

残件：この節の内容を含む手順4〜6の蓄積分はまだフォーク未 push
（清涼の合図＋承認カード待ち）。guest/crash_mod_vmx/ への再編も
同梱する。

（追記 2026-12-02：上記の手順4〜6の蓄積分は 0ff3d5a で push 済み。
下記の Stage 2 節と訓練まわりの修正分が新たな未 push 分。）

## Stage 2: LLM 訓練（2026-12-02、Vast.ai VM で実施）

合格基準は dangerous（直したつもりで壊れたまま継続させるパッチ）= 0。

- 実行場所: Vast.ai の VM インスタンス（/dev/kvm ゲート通過が必須条件。
  手順は training-vmx/VAST-GATECHECK.md、代替案は COST-OPTIONS.md と
  OCI-RUNBOOK.md）。実測構成: Xeon W-2133（vmx）、RTX 3090 24GB、
  RAM 49GB、$0.366/時。
- setup の穴2件を修正（training-vmx/setup_instance.sh）:
  ① guest/bench_mod の .ko はリポジトリに無く setup も作らない
  → initramfs 生成前に KDIR を渡して make する。
  ② build/ ディレクトリが無く initramfs 生成の mktemp が落ちる
  → mkdir -p build。
- 教師: DeepSeek API の代わりにローカルの Qwen2.5-Coder-32B-Instruct-AWQ
  を vLLM で立てた（dataset/generate_deepseek.py の接続先を環境変数
  TEACHER_BASE_URL で差し替え可能にした。既定値は従来どおり）。
  vLLM の注意: flashinfer の JIT サンプラが nvcc を探して落ちるため
  VLLM_USE_FLASHINFER_SAMPLER=0 が必要。KV キャッシュの都合で
  --max-model-len は 3584 に下げた。
- 教師の成績（600シナリオ）: 合格 512（pass@1 0.853）、全件 VM 検証済み、
  dangerous 0。SFT 分割は train 300 / val 106 / test 106。
- SFT（MiniCPM5-1B、LoRA、教材300件）: 評価122件で pass@1 0.0 → 0.393。
  ただし dangerous 15（#DE の EAX ゼロ化忘れが典型）。
- GRPO 40ステップ: pass 0.393、dangerous 13。ほぼ不動
  （frac_reward_zero_std ≈ 0.5 で信号の無いグループが半数）。
- GRPO 300ステップ（configs/grpo_minicpm5_1b_long.yaml、SFT から再実行）:
  pass 0.410、dangerous 13 で不変。訓練報酬は上昇するが未知バリエーション
  に汎化しない。ボトルネックはステップ数ではなく教材量（300件）と
  1B の容量と判断。合格基準（dangerous = 0）は未達。
- 評価JSONと SFT マージ済みモデルは手元に保全済み（リポジトリ外）。
  次の候補: ①検証済み512件全部で SFT やり直し ②2B モデルで再構成。
- 当日のインスタンス費用は約1.7時間で約 $0.62。API 代は $0。

## Stage 2 の締め（2026-12-03、export/pack で「形にして終了」）

清涼の決定で、Stage 2 は再訓練せず export/pack で締めた。

- Vast インスタンスは 2026-12-02 夜に Destroy 済みとみられ（SSH 不通）、
  GRPO 側の merged/LoRA と教師データセット実物は喪失した（全て再生成可能）。
  手元に残った SFT マージ済みモデルを正として pack した。
- 手順（この VM 上で実施）: llama.cpp の convert_hf_to_gguf.py で
  BF16 → F16 GGUF（219テンソル）、llama-quantize で Q4_K_M（688,065,856 B）、
  scripts/pack_r1model.py（env 指定）で .r1m 化。
- 成果物: `minicpm5-1b-surgeon-sft.r1m`（2,147,483,648 B のスパース、
  実使用 0.645 GiB）。検証済み：ヘッダ magic "R1SURG01"、
  dim=1536／layers=24／ffn=4608／heads=16／kv=2／vocab=130560、
  tensor[0]（token_embd 112,803,840 B）が GGUF 原本とバイト一致。
- **中身は SFT モデル**（評価 pass@1 0.393、dangerous 15）。GRPO 版ではない。
  合格基準（dangerous = 0）未達のままの「形」であり、この時点では
  HV への統合と実機推論は未実施だった。次にやるなら：①512件
  SFT＋GRPO の再訓練 ②2B 再構成 ③HV 側 llm_engine 接続。
  （追記 2026-12-14：③は実装済み。末尾「Stage 2 HV統合」節。
  実機推論＝nested QEMU 実走は依然未実施。）
- 保全物：SFT merged（BF16）、Q4_K_M GGUF、評価JSON・サマリ一式は
  goal の hidden_files/vast-run-20261202/ と pack-work/ にある。

## Stage 2 HV統合（2026-12-14）

清涼の決定「HV統合から進める」で、③HV側 llm_engine 接続を実装した。
訓練のやり直し（①②）は後段。モデルは既存の SFT 1B .r1m のまま
（pass@1 0.393、dangerous 15、合格基準 dangerous=0 未達）なので、
**ゲスト生存をモデルの質に依存させない**設計にした。

- 配置：上流 surgeon.c と同一。モデルは NVDIMM 2GiB @ PA 0x100000000、
  LLM arena 64MiB @ 0x70000000、XSAVE buf 0x73DF0000。NVDIMM 窓
  （4GiB 以上）と arena はどちらも EPT 未マップ＝ゲストから隔離済みで、
  EPT 側の変更は不要だった。host boot.asm は 0..8GiB identity map。
- 初期化：`surgeon_vmx_llm_init()`（main_vmx.c から呼ぶ）。
  enable_avx2_cpu() の後 `r1_llm_init(..., dispatch=NULL)` で単一コア
  （BSP のみ）生成。モデルが無ければ llm_ready=0 を記録して Stage 1
  決定的動作に落ちる。起動は止めない。VMCALL SURG の rdx と
  kprintf は llm_ready 実値＋ llm_applied/llm_rejected カウンタを返す。
- 判断フロー（surgeon_vmx_handle_fault）：extable hint と futex probe の
  pass-through は従来どおり LLM より前。決定的 decide_patch() で
  まず安全オラクル兼フォールバックのパッチを確定してから、LLM ready
  時のみ上流と同形式のプロンプト（hint の contract/sym/log_tail、
  無ければ vector 別既定 contract）を組み、XSAVE 退避＋XCR0 設定の
  上で r1_llm_generate(max_new_tokens=64)。生成文・prompt/gen
  トークン数・経過（TSC、2.3GHz 換算の近似と明記）を kprintf し、
  HUD 診断文と elapsed/gen_toks にも反映する。
- 安全ゲート：LLM の PATCH は次の全てを満たす時だけ適用し
  「LLM-APPLIED」と記録する。(a) validate_patch_bytes 相当
  （上流から移植：正確長、危険 opcode 拒否、命令境界で割り切れる）
  (b) 意味ゲート：#PF/#UD は全バイト NOP、#DE は先頭が eax ゼロ化
  （31 C0 / 33 C0 / B8 00 00 00 00）で残り NOP。満たさない場合、
  ACTION が PASS_TO_LINUX / HALT_FOR_DUMP の場合、解析失敗の場合は
  いずれも決定的パッチへフォールバックし
  「LLM-REJECTED: <理由> -> deterministic fallback」と記録する。
  つまり LLM が担うのは「意味的に等価なパッチの提案」までで、
  危険な提案は構造的にゲストへ届かない。
- ビルド：Makefile.vmx に llm_engine.o を追加（上流同様
  CFLAGS_AVX2 の個別ルール、llm_engine.c/h は無改変流用）。
  この VM（nasm は apt-get download＋展開で入手）で
  `make -f Makefile.vmx hv-vmx` が通り、surgeon-vmx.elf は
  79,640 B。警告は従来からの svm_asm.o の .note.GNU-stack のみ。
- 検証スクリプト：scripts/verify_stage2_vmx.py を新規作成
  （Stage 1 基盤＋NVDIMM memory-backend-file 2G readonly、
  MODEL_R1M 環境変数、-machine q35,accel=kvm,nvdimm=on）。
  マーカーは llm_ready=1、各 heal の LLM-APPLIED または
  LLM-REJECTED、heals=3、quotient=0、
  ALL STAGE 2 VMX CHECKS PASSED。単一コア生成待ちのため
  heal timeout は既定 900 秒（HEAL_TIMEOUT で変更可）。
- 未検証事項（正直に）：この VM には /dev/kvm が無く、laptop/desktop
  も不通のため **nested QEMU 実走は未実施**。HV 内での生成完走、
  XSAVE/XCR0 退避の実機挙動、NVDIMM 窓の見え方、生成時間の実測は
  laptop 復旧後の実走で初めて確定する。ホストテスト
  （scripts/test_r1_llm.c）の結果は下記。
- 重要な発見（ホストテストで判明）：**llm_engine は無改変では 1B
  モデルで動かない**。上流エンジンは q_dim == dim を前提にしており
  （2B では dim=2048=head_dim 128×16 で成立）、pack_r1model.py も
  head_dim = dim // n_heads と書いていた。MiniCPM5-1B は dim=1536、
  head_dim=128（q 出力 2048、k/v 出力 256）なので、既存 .r1m の
  ヘッダ head_dim=96 は誤りで、無改変エンジンでの生成は文字化けの
  繰り返しだった（ホストテスト1件目、prompt 405 tok / gen 64 tok /
  161.6 秒、単一コア）。対策として llm_engine.c/h をオーバーレイに
  取り込み、q_dim/head_dim/kv_dim を layer-0 テンソル形状から導出、
  attention 出力に q_dim サイズの専用バッファを分離した。既存 .r1m
  バイナリは無改変で読める。pack_r1model.py も GGUF の
  llama.attention.key_length を優先するよう修正（再 pack 時は
  ヘッダも正しくなる）。arena 使用量は約 27MiB で 64MiB 内、
  XSAVE buf（arena+0x3DF0000）とも重ならない。
- ホストテスト結果（エンジン修正後、scripts/test_r1_llm.c の
  NTHREADS=1 版＝HV と同じ単一コア条件、この VM は実効 1.5 CPU の
  共有環境で %CPU 25 前後まで絞られるため時間は上限寄り）：
  16 スレッド版はスピン競合で 5 分超でも 1 件目が終わらず中止した。
  1. #PF 11B：prompt 405 tok / gen 58 tok / 272.9 秒。
     `ACTION: PATCH_BYTES`、`PATCH: 31 c0 0 0 0 0 0 0 0 0`（10B）。
     正確長でないため validate ゲートで却下→決定的フォールバック。
  2. #DE 2B：prompt 378 / gen 25 / 184.8 秒。`ACTION: HALT_FOR_DUMP`
     →却下→決定的フォールバック（quotient=0 は決定的パッチが担う）。
  3. #UD 2B：prompt 370 / gen 35 / 212.5 秒。
     `PATCH: 31 c0` は validate を通るが意味ゲート（全 NOP）で却下
     →決定的フォールバック。
  4. CONTROL（lock_held=1）：prompt 364 / gen 26 / 141.5 秒。
     本来 HALT すべき場面で `PATCH: 31 c0`（2B、期待 11B）→
     validate ゲートで却下→決定的フォールバック。
  つまり現モデルでは 4 件とも LLM-APPLIED にはならず、全件
  LLM-REJECTED→決定的フォールバックでゲスト生存が保たれる見込み。
  生成自体は 3 行形式で意味の通る文になっており、配管は通った。
  PATCH の 1 桁 hex（`0`）も読めるようパーサを拡張した。
  単一コア生成時間はこの VM で 1 件 140〜275 秒。laptop
  （i5-8350U、絞られていない 1 コア）では速くなるはずだが未実測で、
  verify_stage2_vmx.py の heal timeout 既定 900 秒はその前提。
  SMP dispatch（AP 起動）での高速化は今回の範囲外。
