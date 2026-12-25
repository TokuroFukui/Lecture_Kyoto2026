---
title: "物理学第二特別講義２<br>「ハンズオンで学ぶ<span>三体核力の基礎」</span>"
layout: single
sidebar:
  nav: "main"
header:
  overlay_image: /assets/images/sagipark.jpeg
  overlay_filter: 0.5
  show_overlay_excerpt: false
---

# 概要

核力はフェムトスケールの量子系である原子核の存在形態やダイナ
ミクスを微視的に理解する鍵である。本講義では、二体核力にとどま
らず、三体核力の基礎を数値計算を通じてハンズオン形式で学ぶ。数
値計算には Python を使用するが、Python の予備知識は必要ない。
また、カイラル有効場理論から導出された核力と原子核構造につい
ても紹介する(こちらはハンズオンではない)。


### 詳細
- [スケジュール](#schedule)
- [講義内容](#lectures)
- [講義資料](#講義資料)
- 板書による講義を基本とする
- 講義に関する質問や、資料・サンプルコードの誤りの連絡は、以下で受け付ける。
  - [GitHub Issues](https://github.com/TokuroFukui/Lecture_Kyoto2026/issues)
  - [メール](mailto:tokuro.fukui@artsci.kyushu-u.ac.jp?subject=京都大学集中講義2026)

# スケジュール
{: #schedule }

## 2026年12月23日〜25日

| 時間 | 12月23日<span>（水）</span> | 12月24日<span>（木）</span> | 12月25日<span>（金）</span> |
| --- | --- | --- | --- |
| 10:30〜12:00 | [第1講 <br> 核力の概観・Yukawa ポテンシャル](#lecture1) | [第4講 <br> パイオンレス有効場理論と二核子散乱](#lecture4) | [第7講 <br> カイラル有効場理論と最近の話題](#lecture7) |
| 13:15〜14:45 | [第2講 <br> テンソル力と重陽子](#lecture2) | [第5講 <br> パイオンレス有効場理論と三体束縛系](#lecture5) | [第8講 <br> テンソル力が誘起する量子もつれ](#lecture8) |
| 15:00〜16:30 | [第3講 <br> 中間子論](#lecture3) | [第6講 <br> Fujita&ndash;Miyazawa 三体核力](#lecture6) | [物理学第二教室談話会](#seminar) |
{: .schedule }

**第1講のみ北館第一講義室（北265）** で行う。第2講以降と談話会の会場は、理学研究科5号館5階・第4講義室。
{: #first-room }

日程・教室の最新情報は[京都大学の案内](https://www.scphys.kyoto-u.ac.jp/education/announce2026.html){:target="_blank"}を参照してほしい。

# 講義内容
{: #lectures }

## 講義資料

{% include materials.html topic="lectures" label="講義資料 PDF" %}

- 未完成であり、随時更新する
  - 最終更新: 2026年12月23日
  - 章により日本語と英語が混在してしまっている
  - [第7講: カイラル有効場理論](#lecture7)と[第8講: テンソル力が誘起する量子もつれ](#lecture8)は講義資料に含まれない

<!-- 以下はシラバスに沿った予定であり、扱う内容や順序は一部変更する場合がある。 -->

## 第1講: 核力の概観・Yukawa ポテンシャル
{: #lecture1}

核力の概観を学んだのち、Yukawa ポテンシャルで重陽子を記述する。

{% include materials.html topic="lecture1" %}

## 第2講: テンソル力と重陽子
{: #lecture2}

 核力の最も重要な非中心力であるテンソル力について学ぶ。
 また、重陽子に関する様々な観測量を計算し、実験値と比較する。


{% include materials.html topic="lecture2" %}

## 第3講: 中間子論
{: #lecture3}

 核力を1つの中間子の交換で表現したポテンシャル（one-boson exchange potential; OBEP）について学ぶ。
 重陽子を OBEP に基づいて記述する。

{% include materials.html topic="lecture3" %}

## 第4講: パイオンレス有効場理論と二核子散乱
{: #lecture4}

低運動量領域で有効な核力理論であるパイオンレス有効場理論について学ぶ。
また、核子--核子散乱を運動量空間で記述する。

{% include materials.html topic="lecture4" %}

## 第5講: パイオンレス有効場理論と三体束縛系
{: #lecture5}

パイオンレス有効場理論を三体束縛系に適用する。
また、三体束縛問題の基礎を学ぶ。

{% include materials.html topic="lecture5" %}

## 第6講: Fujita&ndash;Miyazawa 三体核力
{: #lecture6}

2つの $\pi$ 中間子の交換に基づく Fujita&ndash;Miyazawa 三体核力について学ぶ。
Fujita&ndash;Miyazawa 三体核力の三体束縛系への寄与を調べる。

{% include materials.html topic="lecture6" %}

## 第7講: カイラル有効場理論
{: #lecture7}

カイラル有効場理論の概要と三体核力について学ぶ。
また、カイラル有効場理論が導く核力が核子多体系に及ぼす影響を考える。

- 板書のみ

<!-- {% include materials.html topic="lecture7" %} -->

## 第8講: テンソル力が誘起する量子もつれ
{: #lecture8}

テンソル力が誘起する量子もつれについて学ぶ。
テンソル力の効果を最も単純に扱える重陽子を対象とすることで、
種々の量子もつれ指標が解析的に計算できる。
スピンと軌道自由度間の量子もつれが密度の異方性と密接に関わっていることを議論する。

{% include materials.html topic="lecture8" label="第8講資料" %}

## 物理学第二教室談話会
{: #seminar }

- **タイトル**: 三体核力の "解剖" と核構造
- **概要**: 多体核力を整合的に導くカイラル有効場理論の発展により、三体核力の理解は着実に深まっている。三体核力は原子核のエネルギーや半径、核物質の飽和性といった基本的性質の理解に不可欠だが、その寄与の詳細なメカニズムには未解明な点が多い。そこで我々は、既約テンソル分解を用いて三体核力を "解剖" するアプローチを導入した。本講演ではまず、軽い原子核の殻構造の起源に迫り、特に1階の三体核力がスピン軌道分離を促進することを強調する。続いてCa同位体を取り上げ、魔法数28の形成には0階と1階の成分の競合が重要であることを報告する。最後に、1階の三体核力とDzyaloshinsky&ndash;Moriya相互作用の類似性に着目し、三体核力が誘起する新奇な現象について議論する。

{% include materials.html topic="colloquium" label="談話会資料" %}

## レポート課題
{: #report}

{% include materials.html topic="report" label="レポート課題 PDF" %}

- 提出期限: 2027年1月25日
- 提出方法: 福井宛てにメールで提出(メールアドレスはレポート課題表紙に記載)
