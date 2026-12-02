# VAST-GATECHECK — Stage 2 訓練を Vast.ai の VM で始める前のゲート確認

2026-12-02、清涼の依頼「学習させるのに他に安い手段あるか」で
COST-OPTIONS.md を調べ、Vast.ai の VM インスタンスが本命
（RTX 3090 24GB、OCI A10.1 の約1/10）と出た。
この手順書は、その「$1 未満のゲート確認」を実際に回すためのもの。
**インスタンス作成など課金が発生する手前では必ず清涼の確認を取る。**
OCI 案は決定のまま残してあり、この実験が通れば置き換え、
通らなければ OCI-RUNBOOK.md に戻る。

## なぜ /dev/kvm が関門か（OCI と同じ）

GRPO の報酬検証（verifier/kvm_verifier.py）が
`qemu-system-x86_64 -machine q35,accel=kvm -cpu host` をベタ書き
している。/dev/kvm が無い箱では検証が回らず、パイプラインは
SFT までしか進めない。setup_instance.sh の [0/5] ゲートが
この判定をする。

Vast 固有の注意：Vast の VM インスタンスは KVM ゲスト＋GPU
パススルーだが、それだけではゲスト内に /dev/kvm が見えるとは
限らない。ネストした KVM には、ホスト側の KVM が VT-x / AMD-V
をゲストへ渡している必要がある。Vast の公式 docs はこの点を
保証していない → だから最小構成で実地確認する。
VM 対応はホストごとの任意機能で、VM テンプレートを選ぶと
VM 非対応のホストは検索結果から隠れる（公式 docs）。

## 分担

- 作成は清涼がコンソールで（よかには Vast のコネクタも認証情報も無い。
  OCI と同じ分担）。
- 作成後、公開 IP と SSH の接続情報が分かれば、よかが SSH で
  ゲート判定までやれる。

## 第0段：課金なしの準備

0. Vast.ai のアカウントを作り、クレジットを追加する
   （最低額は画面で確認。ゲート確認だけなら数十セント規模）。
1. **SSH 公開鍵を先に Keys 欄へ登録する（必須）**。公式 docs：
   VM を作る前に鍵が無いと、その VM には入れない。
   起動後の鍵の変更はできない。

## 第1段：最小構成で /dev/kvm ゲート確認（要・課金前確認）

1. テンプレート：Templates タブから **Ubuntu 22.04 VM** を選ぶ
   （おすすめ表示だけに絞らず「全てのテンプレート」から探す）。
   Docker 用テンプレートと間違えないこと。
2. Search タブでオファーを選ぶ ★ここから課金：
   - GPU: RTX 3090 24GB ×1（最安のもの。COST-OPTIONS.md の
     集計では中央値 約$0.20/時、最安 約$0.14/時）
   - VM テンプレート選択時は VM 対応ホストだけが表示される
   - interruptible（中断可）より on-demand を優先
     （ゲート確認は10〜20分で終わるので、どちらでも $1 未満）
   - 表示価格が最終確認。画面の値と違うと思ったら借りない
3. Instances タブで作成を見届け、カードの **> _CONNECT** が
   出たら表示される SSH コマンドで入る。VM は起動が遅め。
4. SSH で入り、まず手で判定する（何も入れない）:
   - `ls -l /dev/kvm`
   - `egrep -c '(vmx|svm)' /proc/cpuinfo`
   - `nvidia-smi`（ドライバが入っていれば 3090 が見える）
   - `sudo apt-get install -y cpu-checker && kvm-ok`
     （"KVM acceleration can be used" が出れば合格）
   結果を清涼へ報告する。
5. 分岐:
   - **/dev/kvm あり＋kvm-ok 合格** → setup_instance.sh を流して
     よいか改めて確認し、承認が出たら実行。run_pipeline.sh は
     check ステージまで進め、訓練本実行の前に再度確認する。
     （決定的な証明は verifier が実際に QEMU/KVM で回ること）
   - **/dev/kvm 無し** → インスタンスを即 destroy して課金を
     止め、結果を報告する。1台のホストの失敗は Vast 全体の
     否定ではないが、別ホストでの再試行も新たな課金判断なので、
     清涼の判断を仰ぐ。次は OCI-RUNBOOK.md に戻る。
6. 後片付け: **確認が終わったら destroy する（stop ではダメ）**。
   Vast は実行時間に加え、インスタンスが存在する間の
   ストレージにも課金される（公式 Concepts）。
   残すとストレージ課金が続く。

## 第2段：本実行（第1段の結果を受けて別途確認）

- OCI-RUNBOOK.md の第2段と同じ：run_pipeline.sh のステージ順
  check → model → teacher → sft → grpo → eval → export → pack。
  中断しても runs/.done-<stage> マーカーで再開できる。
  マーケットプレイス型でホスト品質にばらつきがあるため、
  中断耐性はこの再開マーカーで吸収する。
- DeepSeek API キーはインスタンス上の .env にだけ置く
  （チャットやコミットに含めない）。Vast の認証情報も同様。
- 合格基準は精度より先に「危険パッチ 0」。
- 所要時間と費用の見積もりは、第1段と check / teacher の
  実測を見てから出す（現時点の数字は当てにしない）。

## 記録

- ゲート確認の結果（ホスト、リージョン、/dev/kvm の有無、
  kvm-ok の出力、nvidia-smi の出力、実費）は PORTING.md と
  日次メモに残す。
- この runbook の変更も files/ 側で管理し、フォークへの
  push は清涼の合図が出たときにまとめて行う。

## 出典（2026-12-02 確認）

- Vast.ai 公式 docs「Linux Virtual Machines」
  https://docs.vast.ai/linux-virtual-machines
  （VM は KVM、Ubuntu 22.04 VM テンプレート、SSH 鍵は作成前
  必須、SSH のみで起動、起動は遅め）
- Vast.ai 公式 docs「VMs」（ホスト側）
  https://docs.vast.ai/host/vms
  （VM 対応はホストごとの任意機能。VM テンプレート選択時は
  非対応ホストが検索結果から隠れる）
- Vast.ai 公式 docs「Concepts」
  https://docs.vast.ai/guides/concepts
  （インスタンスは実行時間に秒単位で課金＋存在する間の
  ストレージ課金）
- 価格は COST-OPTIONS.md（2026-11-28〜12-01 時点の集計値）。
  契約前に必ず画面の表示で再確認すること。
