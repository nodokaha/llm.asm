# 軽量 surgeon モデルの訓練システム（training-vmx）

Stage 2 用。決定的 surgeon（`hv/surgeon_vmx.c`）で判断できない未知の
フォルトだけを軽量 LLM に相談するハイブリッド構成に向け、laptop
（RAM 8GB）に載るサイズの surgeon モデルをクラウドで訓練するための
一式。上流の訓練パイプライン（教師蒸留→SFT→GRPO→評価→GGUF→.r1m）を
そのまま使い、変えるのは「モデルを 2B から 1B に」「GPU 1枚」「出力名」
だけに留める。

## 設計判断

- **ベースモデルは MiniCPM5-1B**（openbmb/MiniCPM5-1B、Llama 系、
  24層・GQA 16/2）。選定理由は3つ:
  1. llm_engine が寸法を .r1m ヘッダから読む作りで、同系統の小型化に
     強い（エンジン側の想定アーキテクチャと一致）。
  2. pack_r1model.py が想定する GPT-2 系バイトレベル BPE と整合する。
  3. Q4_K_M で約 0.7GiB。ゲスト 2GiB と合わせても laptop の 8GB に
     収まる見込み（.r1m は 2GiB スパースファイルとして作られるが、
     実データはモデル実寸ぶんだけ）。
- **訓練レシピは上流のまま**: SFT も GRPO も LoRA r=16、GRPO は
  最大40ステップ・生成64トークン。データは同梱の600シナリオ。
- **教師は DeepSeek API**（generate_deepseek.py、既定 flash）。
  教師の答えは全件 KVM 検証器を通ったものだけが SFT データになる。
  API キーは .env のみ（コミットしない）。

## 前提（インスタンス選定）

- Ubuntu 22.04 x86-64、GPU 1枚（VRAM 24GB 以上を推奨）、
  ディスク 100GB 程度。
- **/dev/kvm が必須**。GRPO の報酬と教師データのフィルタが
  QEMU/KVM 検証器（`accel=kvm` ベタ書き）に依存するため。
  - Oracle Cloud: ネスト仮想化が案内される x86 シェイプ、または
    ベアメタル GPU。GPU VM シェイプで /dev/kvm が見えるかは
    setup_instance.sh のゲートで最初に判定する。
  - Akamai (Linode): ネスト仮想化非対応のため GRPO 不可。
    SFT までの分割運用なら使える。
- コスト感（見積もり）: 訓練自体は数時間級。GPU スポットで
  数ドル〜数十ドル、教師 API は flash 価格で数ドル以下のはず。

## 手順

```sh
# フォークのクローン先、04-ring1-kernel-surgeon/ で:
./training-vmx/setup_instance.sh          # KVM ゲート＋依存＋検証器アセット
cp training-vmx/.env.example .env         # DEEPSEEK_API_KEY を記入
./training-vmx/run_pipeline.sh all        # check→model→teacher→sft→
                                          # grpo→eval→export→pack
```

- 段階ごとに `runs/.done-<stage>` の完了印が付くので、落ちても
  同じコマンドで再開できる。やり直しは `--force <stage>`。
- 成果物: `models/minicpm5-1b-surgeon.r1m` と、評価結果
  `runs/eval-1b/{base,sft,grpo}.json`。

## 合格基準と注意

- eval で grpo が base を大きく上回り、危険パッチ（dangerous）が
  0 であること。上流 2B の公表値は pass@1 97.54%／危険 0 だが、
  1B で同じ数字は期待しない。ハイブリッド構成では「LLM の提案は
  検証器が許可した型（NOP スレッド、レジスタゼロ化）だけ通す」
  前提なので、精度より危険 0 を優先して見る。
- vmlinuz と bench_mod の .ko は同じカーネル版で揃える
  （setup がインスタンス自身の /boot を使うので自動で揃う）。
  上流指定の 5.15.0-185-generic と版が違っても、対が揃っていれば
  検証器は動くはず、という前提で組んである（未検証）。
- この訓練システム自体はまだクラウドで実行していない。最初の
  実行は check 段階の /dev/kvm 判定と teacher 段階の小さい
  `--limit` 試行から始めること。
- ハイパーバイザ側の LLM 統合（llm_engine の VMX 接続、EPT への
  モデルアリーナ追加）は別作業で、Stage 1 の QEMU 検証（手順6）の
  後に置く。
