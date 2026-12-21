---
title: "物理学第二特別講義２<br>「ハンズオンで学ぶ<span>三体核力の基礎」</span>"
layout: single
sidebar:
  nav: "main"
header:
  overlay_image: /assets/images/FC9DE5D1-7D8A-4449-92D2-A5C4226F4E20_1_105_c.jpeg
  overlay_filter: 1.0
  show_overlay_excerpt: false
---

# 概要

陽子と中性子を結びつける核力は、原子核の構造をどのように決めるのだろうか。本講義では、まず二つの核子の間に働く力を調べ、次に三つの核子が同時に関わる三体核力の役割を考える。Pythonで数値計算を行い、核力の性質をハンズオン形式で学ぶ。Pythonの予備知識は必要ない。

最後に、カイラル有効場理論に基づく核力と原子核構造の研究を紹介する。

[スケジュール](#schedule)と[講義内容（予定）](#lectures)を以下に示す。講義資料とサンプルコードは、各項目に順次掲載する。

講義に関する質問や、資料・サンプルコードの誤りの連絡は、以下で受け付ける。

- [GitHub Issues](https://github.com/TokuroFukui/Lecture_Kyoto2026/issues)
- [メール](mailto:tokuro.fukui@artsci.kyushu-u.ac.jp?subject=京都大学集中講義2026)

# スケジュール
{: #schedule }

## 2026年12月23日〜25日

| 時間 | 12月23日<span>（水）</span> | 12月24日<span>（木）</span> | 12月25日<span>（金）</span> |
| --- | --- | --- | --- |
| 10:30〜12:00 | [第1講](#first-room) | 第4講 | 第7講 |
| 13:15〜14:45 | 第2講 | 第5講 | 第8講 |
| 15:00〜16:30 | 第3講 | 第6講 | [談話会](#colloquium) |
{: .schedule }

**第1講のみ北館第一講義室（北265）** で行う。第2講以降と談話会の会場は、理学研究科5号館5階・第4講義室。
{: #first-room }

日程・教室の最新情報は[京都大学の案内](https://www.scphys.kyoto-u.ac.jp/education/announce2026.html)を参照してほしい。

# 講義内容（予定）
{: #lectures }

以下はシラバスに沿った予定であり、扱う内容や順序は一部変更する場合がある。

## 核物理の基本事項

核力はどのくらいの距離まで届き、どれほど強いのか。簡単な模型を使い、Pythonで計算しながら調べる。

{% include materials.html topic="basics" %}

## 二体束縛問題

陽子と中性子が束縛した重陽子を例に、Rayleigh–Ritzの変分法を学ぶ。テンソル力が重陽子の波動関数に与える影響を調べる。

{% include materials.html topic="bound" %}

## 二体散乱問題

中間子の交換によって核力がどのように生じるかを考える。二つの核子の散乱を取り上げ、スピン軌道力の働きを調べる。

{% include materials.html topic="scattering" %}

## 三体束縛問題

三つの核子からなる原子核の束縛状態を計算する。藤田・宮沢型の三体核力を加えると、束縛エネルギーがどう変わるかを調べる。

{% include materials.html topic="three_body" %}

## 最近の話題

カイラル有効場理論から三体核力がどのように導かれるかを紹介し、原子核の構造に及ぼす影響を考える。

{% include materials.html topic="topics" %}

## 物理学第二教室談話会
{: #colloquium }

{% include materials.html topic="colloquium" label="談話会資料" %}

## レポート問題

{% include materials.html topic="report" label="レポート問題" %}
