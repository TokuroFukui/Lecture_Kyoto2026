# 京都大学 集中講義 2026 by 福井徳朗

## 物理学第二特別講義２「ハンズオンで学ぶ三体核力の基礎」

- [講義ウェブサイト](https://tokurofukui.github.io/Lecture_Kyoto2026/)
- [質問・修正の連絡（GitHub Issues）](https://github.com/TokuroFukui/Lecture_Kyoto2026/issues)

## 演習用ノートブック

[講義ウェブサイトの各講の欄](https://tokurofukui.github.io/Lecture_Kyoto2026/#lecture1)から、サンプルコードをダウンロードするか、Google Colab で開くことができる。

- [第1講 Yukawa ポテンシャル](src/notebooks/1/gem_yukawa_public.ipynb)
- [第2講 テンソル力と重陽子](src/notebooks/2/gem_tensor_public.ipynb)
- [第3講 中間子論（OBEP）](src/notebooks/3/)
- [第4講 パイオンレス有効場理論と二核子散乱](src/notebooks/4/)
- [第5講 パイオンレス有効場理論と三体束縛系](src/notebooks/5/)
- [第6講 Fujita–Miyazawa 三体核力](src/notebooks/6/)

第4講は [Google Colab で開く](https://colab.research.google.com/github/TokuroFukui/Lecture_Kyoto2026/blob/main/src/notebooks/4/ls_pionless_public.ipynb) と、最初のコードセルでモジュールと PWA93 のデータを取得できる。手元の Jupyter では、[演習用 ZIP](https://tokurofukui.github.io/Lecture_Kyoto2026/assets/downloads/ls_pionless_public.zip) を展開して `ls_pionless_public.ipynb` を開く。

第5講は [Google Colab で開く](https://colab.research.google.com/github/TokuroFukui/Lecture_Kyoto2026/blob/main/src/notebooks/5/gem3b_pionless_public.ipynb) と、最初のコードセルで GEM のモジュール、チャネル表、二体力の低エネルギー定数を取得できる。手元の Jupyter では、[演習用 ZIP](https://tokurofukui.github.io/Lecture_Kyoto2026/assets/downloads/gem3b_pionless_public.zip) を展開して `gem3b_pionless_public.ipynb` を開く。

第6講は [Google Colab で開く](https://colab.research.google.com/github/TokuroFukui/Lecture_Kyoto2026/blob/main/src/notebooks/6/gem3b_OBEP%2BFM_public.ipynb) と、最初のコードセルで OBEP と Fujita–Miyazawa 三体力の計算に必要なモジュールとチャネル表を取得できる。手元の Jupyter では、[演習用 ZIP](https://tokurofukui.github.io/Lecture_Kyoto2026/assets/downloads/gem3b_OBEP+FM_public.zip) を展開して `gem3b_OBEP+FM_public.ipynb` を開く。

<!-- 第3講では `obep.py` を編集します。Colab では最初のコードセルを実行すると、必要な5つのモジュールがそろいます。手元の Jupyter では、ZIP を展開してから中のノートブックを開いてください。 -->

<!-- ## ウェブサイトの更新 -->

<!-- GitHub Pages の公開元は `main` ブランチの `docs/` です。 -->

<!-- - **概要・時間割・講義内容**　[docs/index.md](docs/index.md) の見出しと本文を編集します。順序を変えるときは、各項目の末尾の `{% include materials.html ... %}` も一緒に移動します。 -->
<!-- - **配布ファイルの更新**　`src/notebooks/` 内の公開版を編集した後、リポジトリ直下で `python3 scripts/build_downloads.py` を実行し、`docs/assets/downloads/` の生成物も一緒にコミットします。 -->

<!-- 第1講〜第8講の共通 PDF は `lectures` の `pdf` に一度だけ指定します。「講義内容（予定）」の冒頭にリンクが1つ表示されます。談話会とレポートは、それぞれ `colloquium` と `report` の `pdf` に指定します。 -->

<!-- 各講のボタンは `docs/_data/materials.yml` で設定します。`notebook` は配布ファイルのパス（docs/ から）、`colab` は .ipynb のパス（リポジトリ直下から）です。空の文字列は「準備中」、空の項目（例 `lecture7: {}`）は非表示です。 -->
