# OCI-RUNBOOK — Stage 2 訓練を Oracle Cloud で始める手順

2026-12-02、清涼の決定：クラウドは **Oracle (OCI)**。Akamai は
SFT のみの代替として記録に残す。**インスタンス作成など課金が
発生する手前では必ず清涼の確認を取る。** この手順書の第1段が
最初の確認対象。

## なぜ /dev/kvm が関門か

GRPO の報酬検証（verifier/kvm_verifier.py）が
`qemu-system-x86_64 -machine q35,accel=kvm -cpu host` をベタ書き
している。/dev/kvm が無いインスタンスでは検証が回らず、
パイプラインは SFT までしか進めない。setup_instance.sh の
[0/5] ゲートがこの判定をする（落ちたら何も入れずに終了する）。

事前調査（2026-12-02、ウェブ）：
- VM.GPU.A10.1 はサードパーティのシェイプ情報で nested
  virtualization「Not supported」。公式サポート外でも実機で
  /dev/kvm が見えるかは未確認 → だから最小構成で実地確認する。
- ベアメタル（BM.GPU.A10.4）は仮想化を挟まないので KVM は
  ネイティブに使える（OCI 上で KVM を動かす公開事例あり）。
- CPU の Flex シェイプ（VM.Standard.E5.Flex / VM.Standard3.Flex）
  は Oracle 公式に nested virtualization 対応とされている。
  ただし訓練（GPU）と検証（KVM）を別インスタンスに分ける構成は
  パイプライン側の改修が要る（検証器はローカル subprocess 前提）。

## 第1段：最小構成で /dev/kvm ゲート確認（要・課金前確認）

0. 事前（課金なし）：テナンシに GPU.A10 のサービス制限が
   設定されているか確認する。無ければ制限引き上げを申請
   （無料だが反映に時間がかかることがある）。
1. インスタンス作成 ★ここから課金。作成前に清涼の確認を取る：
   - シェイプ: VM.GPU.A10.1（A10 24GB ×1、15 OCPU、240GB RAM）
   - イメージ: Ubuntu 22.04（標準イメージ）
   - リージョン: 東京 (ap-tokyo-1) 優先、在庫が無ければ大阪
   - ブートボリューム: 100GB 程度
   - SSH 公開鍵を登録
   - 費用の目安（推定）: 公式価格表で $2.00/GPU時。この段は
     1時間以内に終わらせるので数ドル規模。作成画面の表示価格が
     最終確認になる。
2. SSH で入り、まず手で判定する（何も入れない）:
   - `ls -l /dev/kvm`、`egrep -c '(vmx|svm)' /proc/cpuinfo`
   - `nvidia-smi`（ドライバが入っていれば A10 が見える）
   結果を清涼へ報告する。
3. 分岐:
   - **/dev/kvm あり** → setup_instance.sh を流してよいか
     改めて確認し、承認が出たら実行。run_pipeline.sh は
     check ステージまで進め、訓練本実行の前に再度確認する。
   - **/dev/kvm 無し** → インスタンスを即 terminate して
     課金を止め、結果を報告する。次の選択肢を提示して
     清涼の判断を仰ぐ（いずれも新たな課金判断）:
     a. BM.GPU.A10.4（ベアメタル、KVM ネイティブ、目安 $8/時）
     b. VM.GPU.A10.1 で SFT まで＋検証は CPU Flex 別立て（要改修）
     c. Akamai で SFT のみ（従来の代替案）
4. 後片付け: セッションが終わったら必ず stop / terminate。
   ブートボリュームを残すか消すかもその場で決める
   （残すとストレージ課金が続く）。

## 第2段：本実行（第1段の結果を受けて別途確認）

- run_pipeline.sh のステージ順: check → model → teacher →
  sft → grpo → eval → export → pack。中断しても
  runs/.done-<stage> マーカーで再開できる。
- DeepSeek API キーはインスタンス上の .env にだけ置く
  （チャットやコミットに含めない）。OCI の認証情報も同様。
- 合格基準は精度より先に「危険パッチ 0」。
- 所要時間と費用の見積もりは、第1段と check / teacher の
  実測を見てから出す（現時点の数字は当てにしない）。

## 記録

- ゲート確認の結果（シェイプ、リージョン、/dev/kvm の有無、
  nvidia-smi の出力、実費）は PORTING.md と日次メモに残す。
- この runbook の変更も files/ 側で管理し、フォークへの
  push は清涼の合図が出たときにまとめて行う。
