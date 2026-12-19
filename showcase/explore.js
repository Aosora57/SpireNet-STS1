"use strict";
const el = id => document.getElementById(id);
const {panels, floors} = JSON.parse(el("data").textContent);
const models = Object.keys(panels);
const outcome = r => r[3] ? "截断" : r[2] ? "通关" : "未通关";
const labels = ["都未通关", "仅 40 亿", "仅 38 亿", "都通关"];
const values = at => models.map(m => panels[m][level][at]);
let level = "10", selected = 4, different = [];
function selectSeed(at, focus = false) {
  const cells = el("matrix").children;
  cells[selected].tabIndex = -1;
  cells[selected].removeAttribute("aria-current");
  selected = at;
  cells[at].tabIndex = 0;
  cells[at].setAttribute("aria-current", "true");
  if (focus) cells[at].focus();
  el("seed").textContent = "SEED " + (62000000 + at);
  el("details").innerHTML = values(at).map((row, i) =>
    '<tr><td>' + models[i] + ' 亿</td><td class="' + (row[2] ? "win" : "loss") + '">' +
    outcome(row) + '</td><td>' + row[0] + '</td><td>' + row[4] + '</td></tr>').join("");
}
function compare(asc) {
  level = asc;
  different = [];
  document.querySelectorAll("[data-asc]").forEach(b => b.setAttribute("aria-pressed", b.dataset.asc === asc));
  el("stats").innerHTML = models.map(m => {
    const rows = panels[m][level];
    const wins = rows.reduce((n, r) => n + r[2], 0);
    const mean = rows.reduce((n, r) => n + r[0], 0) / rows.length;
    return "<div><span>" + m + " 亿步</span><b>" + (wins / rows.length * 100).toFixed(2) +
      "%</b><span>" + wins + " 胜 <span class='sep'>平均 " + mean.toFixed(2) + " 层</span></span></div>";
  }).join("");
  const counts = [0,0,0,0];
  el("matrix").replaceChildren();
  panels["38"][level].forEach((row, i) => {
    const code = 2 * row[2] + panels["40"][level][i][2];
    counts[code]++;
    if (code === 1 || code === 2) different.push(i);
    const b = document.createElement("button");
    b.className = "c" + code;
    b.tabIndex = -1;
    b.title = (62000000 + i) + " · " + labels[code];
    b.setAttribute("aria-label", b.title);
    b.onclick = () => selectSeed(i);
    b.onkeydown = e => {
      const delta = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-32, ArrowDown:32}[e.key];
      if (!delta) return;
      e.preventDefault();
      selectSeed(Math.min(511, Math.max(0, i + delta)), true);
    };
    el("matrix").append(b);
  });
  el("legend").innerHTML = [3,2,1,0].map(i =>
    '<span><i class="c' + i + '"></i>' + labels[i] + " · " + counts[i] + " 局</span>").join("");
  el("observation").textContent = "方格对比 38 亿和 40 亿步。A" + asc + " 下，两者的通关数相差 " +
    Math.abs(counts[2] - counts[1]) + " 局，有 " + different.length + " 个种子胜负不同。";
  selectSeed(different[0]);
}
el("next").onclick = () => selectSeed(different.find(i => i > selected) ?? different[0]);
document.querySelectorAll("[data-asc]").forEach(b => b.onclick = () => compare(b.dataset.asc));
compare("10");

const rooms = {Neow:"开局", Monster:"普通战斗", MonsterElite:"精英战", MonsterBoss:"首领战",
               TreasureBoss:"首领宝箱", Shop:"商店", Treasure:"宝箱", Event:"事件", Rest:"营火"};
const y = hp => 164 - hp * 1.87;
const points = floors.map(f => f.floor * 20 + "," + y(f.hp)).join(" ");
el("hp").innerHTML =
  '<defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#60c4b3" stop-opacity=".34"/>' +
  '<stop offset="1" stop-color="#60c4b3" stop-opacity="0"/></linearGradient></defs>' +
  [20,40,60,80].map(v => '<path d="M0 ' + y(v) + 'h1000" stroke="#29434e"/>').join("") +
  '<polygon points="0,168 ' + points + ' 1000,168" fill="url(#area)"/>' +
  '<polyline points="' + points + '" stroke="#63d1ba" stroke-width="4" stroke-linejoin="round" fill="none"/>' +
  floors.map(f => '<circle cx="' + f.floor * 20 + '" cy="' + y(f.hp) +
    '" r="' + (f.room === "MonsterBoss" ? "6" : "3") + '" fill="' +
    (f.room === "MonsterBoss" ? "#fac36e" : "#99e1cf") + '"/>').join("") +
  '<path id="marker" stroke="#fac36e" stroke-width="2" stroke-dasharray="6 6"/>' +
  '<circle id="dot" r="9" fill="#09151f" stroke="#fac36e" stroke-width="5"/>';
function floorAt(i) {
  const f = floors[i];
  el("floor").value = i;
  el("marker").setAttribute("d","M" + i * 20 + " 0v168");
  el("dot").setAttribute("cx",i * 20);
  el("dot").setAttribute("cy",y(f.hp));
  document.querySelectorAll("[data-floor]").forEach(b => b.setAttribute("aria-pressed", +b.dataset.floor === i));
  const title = document.createElement("b");
  title.textContent = "第 " + i + " 层　" + rooms[f.room] + "　" + f.hp_in + " → " + f.hp + " HP";
  const detail = document.createElement("p");
  detail.textContent = "第 " + f.act + " 幕　·　出牌 " + f.played + " 次　·　牌组 " + f.deck + " 张　·　" + f.gold + " 金币";
  const changes = document.createElement("p");
  changes.textContent = [f.gained.length && "增加 " + f.gained.join("、"), f.removed.length && "移出 " +
    f.removed.join("、"), f.relics.length && "获得遗物 " + f.relics.join("、")].filter(Boolean).join("　·　") ||
    (i === 50 ? "击败第三幕首领，通关。" : "本层牌组与遗物没有变化。");
  el("summary").replaceChildren(title,detail,changes);
}
el("hp").onclick = e => {
  const bounds = el("hp").getBoundingClientRect();
  floorAt(Math.min(50, Math.max(0, Math.round((e.clientX - bounds.left) * 50 / bounds.width))));
};
el("floor").oninput = e => floorAt(+e.target.value);
document.querySelectorAll("[data-floor]").forEach(b => b.onclick = () => floorAt(+b.dataset.floor));
floorAt(16);
