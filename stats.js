// 正解率の記録と表示（全クイズ共通）
// 変更したら、読み込む側の stats.js?v= の数字を増やす（ブラウザに残った古いファイルが使われるのを防ぐ）
// 問題ごとに [正解数, 回答数] を、「科目/項目/分野/問題」のキーでブラウザに保存する（例: social/prefectures/関東/map/千葉県）。
// キーの先頭部分を指定すると、その範囲を合計できる（social → 社会全体、social/prefectures/関東 → 関東だけ）
window.studyStats = (() => {
  const STORAGE_KEY = 'study_stats';

  function load() {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {};
    } catch {
      return {};
    }
  }

  function add(key, correct, answered) {
    const stats = load();
    const [c, n] = stats[key] || [0, 0];
    stats[key] = [c + correct, n + answered];
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  }

  // 例: 正解率 75%（3/4）
  function text(prefix) {
    let correct = 0, answered = 0;
    Object.entries(load()).forEach(([key, [c, n]]) => {
      if (key !== prefix && !key.startsWith(`${prefix}/`)) return;
      correct += c;
      answered += n;
    });
    return answered ? `正解率 ${Math.round(correct / answered * 100)}%（${correct}/${answered}）` : '正解率 －（0/0）';
  }

  // data-stats="範囲" を付けた要素に正解率を表示する
  function refresh() {
    document.querySelectorAll('[data-stats]').forEach(el => { el.textContent = text(el.dataset.stats); });
  }
  // 「戻る」で戻ってきたときも最新にする
  window.addEventListener('pageshow', refresh);

  return {
    text,
    refresh,
    record: (key, isCorrect) => add(key, isCorrect ? 1 : 0, 1),
    // 不正解と記録した回答を、正解に直す
    correctLast: key => add(key, 1, 0),
  };
})();
