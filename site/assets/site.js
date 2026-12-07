(() => {
  'use strict';
  window.PaiMemLanguage?.init();
  let english = document.documentElement.lang === 'en';
  const menuButton = document.querySelector('.site-menu-toggle');
  const nav = document.querySelector('.site-nav');
  if (menuButton && nav) {
    menuButton.hidden = false;
    menuButton.closest('.site-nav-wrap').classList.add('has-menu');
    const closeMenu = () => {
      menuButton.setAttribute('aria-expanded', 'false');
      nav.classList.remove('is-open');
    };
    menuButton.addEventListener('click', () => {
      const open = menuButton.getAttribute('aria-expanded') !== 'true';
      menuButton.setAttribute('aria-expanded', String(open));
      nav.classList.toggle('is-open', open);
    });
    nav.addEventListener('click', event => {
      if (event.target.closest('a')) closeMenu();
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && menuButton.getAttribute('aria-expanded') === 'true') {
        closeMenu();
        menuButton.focus();
      }
    });
    document.addEventListener('click', event => {
      if (!event.target.closest('.site-nav-wrap')) closeMenu();
    });
    matchMedia('(min-width: 761px)').addEventListener('change', closeMenu);
  }

  if (document.documentElement.classList.contains('home-document')) {
    const header = document.querySelector('.site-header');
    const updateHeaderHeight = () => document.documentElement.style.setProperty('--site-header-height', `${Math.ceil(header.getBoundingClientRect().height)}px`);
    updateHeaderHeight();
    document.addEventListener('paimem:languagechange', updateHeaderHeight);
    if ('ResizeObserver' in window) new ResizeObserver(updateHeaderHeight).observe(header);
    else window.addEventListener('resize', updateHeaderHeight);
  }

  const demo = document.querySelector('[data-pipeline]');
  if (!demo) return;

  const copies = {en: {
    play: 'Play walkthrough', pause: 'Pause', finished: 'Replay walkthrough',
    pool: 'Candidate memories', output: 'Evidence for the agent',
    stages: [
      { kicker: '01 / HYBRID RETRIEVAL', title: 'Find potentially relevant history',
        description: 'Semantic search finds travel and hotel preferences. Keyword search adds exact matches such as “Hangzhou.” RRF combines the candidates.',
        details: ['Dense retrieves M1, M3, M4', 'BM25 retrieves M2, M1, M5', 'M1 appears in both; the merged pool has 5 records'],
        meta: '5 candidates · Merged results',
        result: 'The two routes yield 5 candidates. Later stages assess what supports the current question.' },
      { kicker: '02 / CONTEXTUAL RERANKING', title: 'Read the fragment in context',
        description: '“CNY 600 per night” needs a subject. The previous turn establishes that it is the hotel budget for Hangzhou.',
        details: ['Expand M3 with its neighboring turn', 'Rerank candidates with the question and context', 'Retain 4 relevant records; exclude the meeting'],
        meta: '4 retained · 1 excluded',
        result: 'M3 now has a clear scope: hotel budget. M5 mentions Hangzhou but does not describe a travel preference.' },
      { kicker: '03 / MEMPURSUIT', title: 'Choose evidence that adds information',
        description: 'With three slots, consider what each record adds to the evidence already selected. Step through the three rounds.',
        details: ['M1 covers the transport preference', 'M3 adds the hotel budget', 'M4 adds the preferred hotel location'],
        meta: '', result: '' },
      { kicker: '04 / EVIDENCE ASSEMBLY', title: 'Return original text with its sources',
        description: 'Keep useful context around the selected fragments, remove overlapping coverage, and pass the evidence to the agent.',
        details: ['Keep the question that clarifies M3’s budget', 'Include each shared fragment only once', 'Return original text and session references'],
        meta: '3 selected records · Original evidence',
        result: 'The agent now has transport, budget, and location evidence to plan the trip. Answer generation happens downstream.' }
    ],
    originalTags: {m1:'Transport preference',m2:'Repeated transport',m3:'Budget needs context',m4:'Location preference',m5:'Keyword match'},
    budgetTag: 'Hotel budget', excludedTag: 'Not a preference', repeatedTag: 'Transport already covered',
    selectedTags: {m1:'Transport selected',m3:'Budget selected',m4:'Location selected'},
    rounds: [
      {title:'Round 1 · Choose transport evidence', description:'M1 records a general preference for high-speed rail. Select it first; the hotel budget and location are still missing.', result:'Selected: M1. M2 repeats the transport preference; further evidence should add something else.'},
      {title:'Round 2 · Add the hotel budget', description:'M3 adds the CNY 600 nightly budget. Its neighboring turn makes clear that this constraint applies to the hotel.', result:'Selected: M1 + M3. Transport and budget are covered; hotel location is still missing.'},
      {title:'Round 3 · Add the hotel location', description:'M4 adds the preference for a hotel near a metro station. Three selected records now cover three distinct aspects of the request.', result:'Selected: M1 + M3 + M4. The three-slot budget covers transport, hotel budget, and hotel location.'}
    ],
    roundMeta: round => `${round} of 3 slots filled`,
    announce: (stage, round, title) => `Stage ${stage + 1} of 4${stage === 2 ? `, selection round ${round} of 3` : ''}. ${title}`
  }, zh: {
    play: '播放流程', pause: '暂停', finished: '重新播放',
    pool: '候选记忆', output: '交给 Agent 的证据',
    stages: [
      { kicker: '01 / 混合检索', title: '先找到可能有关的历史',
        description: '语义检索找到出行与住宿偏好，关键词检索补充“杭州”等具体词。RRF 合并两路候选。',
        details: ['Dense 召回 M1、M3、M4', 'BM25 召回 M2、M1、M5', 'M1 双路命中，合并后共有 5 条候选'],
        meta: '5 条候选 · 合并结果',
        result: '两路检索合并为 5 条候选，后续再判断哪些信息能支持当前问题。' },
      { kicker: '02 / 上下文重排', title: '放回对话，明确这句话指什么',
        description: '只看“每晚 600 元以内”还缺少对象。补上前一轮提问，才能确定这是杭州旅行的住宿预算。',
        details: ['为 M3 补充同会话的前一轮提问', '结合当前问题和上下文，重新判断相关性', '保留 4 条相关记忆，排除会议记录'],
        meta: '保留 4 条 · 排除 1 条',
        result: 'M3 的适用对象明确为住宿预算。M5 虽然提到了杭州，但与这次要找的旅行偏好无关。' },
      { kicker: '03 / MEMPURSUIT', title: '每轮补充尚未覆盖的信息',
        description: '返回预算只有 3 条。结合已经选中的记录，逐轮观察下一条证据还能补充什么。',
        details: ['M1 覆盖交通偏好', 'M3 补充住宿预算', 'M4 补充酒店位置'], meta: '', result: '' },
      { kicker: '04 / 结果组织', title: '保留原文和来源，交给 Agent',
        description: '为入选片段保留必要上下文，去掉窗口之间重复覆盖的内容，再将原文证据交给 Agent。',
        details: ['保留解释 M3 预算对象的前一轮提问', '相邻窗口共同覆盖的片段只输出一次', '返回原文证据及对应会话来源'],
        meta: '入选 3 条 · 原文证据',
        result: 'Agent 已获得交通、住宿预算和位置三方面的依据，可以据此安排旅行。回答由下游 Agent 生成。' }
    ],
    originalTags: {m1:'交通偏好',m2:'重复交通信息',m3:'预算待明确',m4:'位置偏好',m5:'关键词命中'},
    budgetTag: '住宿预算已明确', excludedTag: '与偏好无关', repeatedTag: '交通信息已覆盖',
    selectedTags: {m1:'已选 · 交通',m3:'已选 · 住宿预算',m4:'已选 · 酒店位置'},
    rounds: [
      {title:'第 1 轮 · 先覆盖交通偏好',description:'M1 记录了短途优先高铁的偏好。先保留这条，住宿预算和酒店位置仍需要补充。',result:'已选 M1。M2 仍然相关，但重复了交通偏好，后续优先补充其他信息。'},
      {title:'第 2 轮 · 补充住宿预算',description:'M3 提供每晚 600 元以内的约束。相邻提问说明这句话指的是杭州旅行的住宿预算。',result:'已选 M1 + M3。交通和住宿预算已有依据，酒店位置仍待补充。'},
      {title:'第 3 轮 · 补充酒店位置',description:'M4 提供靠近地铁站的偏好。三条入选记录分别补充交通、预算和位置，覆盖当前问题的不同方面。',result:'已选 M1 + M3 + M4。用 3 条预算覆盖交通、住宿预算和酒店位置。'}
    ],
    roundMeta: round => `已选 ${round} / 3 条`,
    announce: (stage, round, title) => `第 ${stage + 1} 阶段，共 4 阶段${stage === 2 ? `；第 ${round} 轮选择，共 3 轮` : ''}。${title}`
  }};
  let copy = copies[english ? 'en' : 'zh'];

  const tabs = [...demo.querySelectorAll('[data-stage]')];
  const rounds = [...demo.querySelectorAll('[data-round]')];
  const rows = new Map([...demo.querySelectorAll('[data-memory]')].map(row => [row.dataset.memory, row]));
  const list = demo.querySelector('.candidate-list');
  const panel = demo.querySelector('.pipeline-scene');
  const previous = demo.querySelector('[data-previous]');
  const next = demo.querySelector('[data-next]');
  const play = demo.querySelector('[data-play]');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const frameStages = [0, 1, 2, 2, 2, 3];
  const stageFrames = [0, 1, 2, 5];
  const selectionOrder = ['m1', 'm3', 'm4'];
  const delays = [3800, 4600, 2800, 3200, 3400, 0];
  let frame = 0;
  let playing = false;
  let timer = null;

  function playbackLabel() {
    play.setAttribute('aria-pressed', String(playing));
    demo.querySelector('[data-play-label]').textContent = playing ? copy.pause : frame === 5 ? copy.finished : copy.play;
    demo.querySelector('[data-play-icon]').textContent = playing ? 'Ⅱ' : frame === 5 ? '↻' : '▶';
    demo.classList.toggle('is-playing', playing);
  }

  function pause() {
    clearTimeout(timer);
    timer = null;
    playing = false;
    playbackLabel();
  }

  function render(target, animate = true, announce = true) {
    frame = Math.max(0, Math.min(5, target));
    const stage = frameStages[frame];
    const round = stage === 2 ? frame - 1 : stage === 3 ? 3 : 0;
    const view = copy.stages[stage];
    const roundView = stage === 2 ? copy.rounds[round - 1] : null;
    const selected = stage >= 2 ? selectionOrder.slice(0, round) : [];
    const oldRects = new Map([...rows].filter(([, row]) => !row.hidden).map(([id, row]) => [id, row.getBoundingClientRect()]));
    const newlySelected = selected.filter(id => !rows.get(id).classList.contains('is-selected'));
    if (typeof demo.getAnimations === 'function') demo.getAnimations({subtree: true}).forEach(animation => animation.cancel());

    demo.dataset.currentStage = String(stage);
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === stage));
      tab.tabIndex = i === stage ? 0 : -1;
      tab.classList.toggle('is-complete', i < stage);
    });
    panel.setAttribute('aria-labelledby', `pipeline-tab-${stage}`);
    demo.querySelector('[data-stage-kicker]').textContent = view.kicker;
    demo.querySelector('[data-stage-title]').textContent = roundView ? roundView.title : view.title;
    demo.querySelector('[data-stage-description]').textContent = roundView ? roundView.description : view.description;
    const details = demo.querySelector('[data-stage-details]');
    details.replaceChildren(...view.details.map(text => {
      const item = document.createElement('li');
      item.textContent = text;
      return item;
    }));
    demo.querySelector('[data-board-title]').textContent = stage === 3 ? copy.output : copy.pool;
    demo.querySelector('[data-board-meta]').textContent = stage === 2 ? copy.roundMeta(round) : view.meta;
    demo.querySelector('[data-board-result]').textContent = roundView ? roundView.result : view.result;
    demo.querySelector('.retrieval-routes').hidden = stage !== 0;
    demo.querySelector('.selection-rounds').hidden = stage !== 2;
    demo.querySelector('.coverage').hidden = stage < 2;
    rounds.forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.round) === round)));
    demo.querySelectorAll('[data-coverage]').forEach(tag => tag.classList.toggle('is-covered', Number(tag.dataset.coverage) < round));

    // Match the illustrated RRF ranks; contextual reranking then promotes M3.
    const order = stage === 0 ? ['m1', 'm2', 'm3', 'm4', 'm5'] : stage === 3 ? ['m1', 'm3', 'm4', 'm2', 'm5'] : ['m1', 'm3', 'm2', 'm4', 'm5'];
    order.forEach(id => {
      const row = rows.get(id);
      row.hidden = stage === 3 ? !selected.includes(id) : stage >= 2 && id === 'm5';
      row.classList.toggle('is-selected', selected.includes(id));
      row.classList.toggle('is-muted', stage === 1 && id === 'm5');
      row.classList.toggle('is-redundant', stage === 2 && id === 'm2');
      let tag = copy.originalTags[id];
      if (stage >= 1 && id === 'm3') tag = copy.budgetTag;
      if (stage >= 1 && id === 'm5') tag = copy.excludedTag;
      if (stage === 2 && id === 'm2') tag = copy.repeatedTag;
      if (selected.includes(id)) tag = copy.selectedTags[id];
      row.querySelector('[data-candidate-tag]').textContent = tag;
      row.querySelector('.candidate-state').textContent = selected.includes(id) ? '✓' : stage >= 1 && id === 'm5' ? '×' : stage === 2 && id === 'm2' ? '—' : '·';
      const context = row.querySelector('[data-context]');
      if (context) context.hidden = stage === 0 || stage === 2 && round < 2;
      list.append(row);
    });

    previous.disabled = frame === 0;
    next.disabled = frame === 5;
    demo.querySelector('[data-step-position]').textContent = `0${stage + 1} / 04${stage === 2 ? ` · ${round}/3` : ''}`;
    playbackLabel();
    if (announce) demo.querySelector('[data-pipeline-announcement]').textContent = copy.announce(stage, round, roundView ? roundView.title : view.title);

    demo.classList.remove('is-transitioning');
    if (animate && !reducedMotion.matches) {
      void demo.offsetWidth;
      demo.classList.add('is-transitioning');
      rows.forEach((row, id) => {
        if (row.hidden || typeof row.animate !== 'function') return;
        const before = oldRects.get(id);
        const after = row.getBoundingClientRect();
        if (before && Math.abs(before.top - after.top) > 1) {
          row.animate([{transform: `translateY(${before.top - after.top}px)`}, {transform: 'translateY(0)'}], {duration: 480, easing: 'cubic-bezier(.2,.7,.2,1)'});
        } else if (!before || newlySelected.includes(id)) {
          row.animate([{opacity: .35, transform: 'translateX(9px)'}, {opacity: 1, transform: 'translateX(0)'}], {duration: 420, easing: 'ease-out'});
        }
      });
    }
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      if (!playing) return;
      render(frame + 1);
      if (frame === 5) pause();
      else schedule();
    }, delays[frame]);
  }

  function start(fromBeginning = false) {
    pause();
    if (fromBeginning || frame === 5) render(0);
    playing = true;
    playbackLabel();
    schedule();
  }

  function goTo(target) {
    pause();
    render(target);
  }

  // Reserve enough space for every stage on desktop so playback does not move
  // the controls or the following screen. Small screens keep natural heights.
  function sizeScene() {
    const current = frame;
    panel.style.minHeight = '';
    if (matchMedia('(min-width: 761px)').matches) {
      let height = 0;
      frameStages.forEach((_, index) => {
        render(index, false, false);
        height = Math.max(height, panel.getBoundingClientRect().height);
      });
      panel.style.minHeight = `${Math.ceil(height)}px`;
    }
    render(current, false, false);
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => goTo(stageFrames[index]));
    tab.addEventListener('keydown', event => {
      let target;
      if (event.key === 'ArrowRight') target = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') target = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') target = 0;
      else if (event.key === 'End') target = tabs.length - 1;
      else return;
      event.preventDefault();
      goTo(stageFrames[target]);
      tabs[target].focus();
    });
  });
  rounds.forEach(button => button.addEventListener('click', () => goTo(Number(button.dataset.round) + 1)));
  previous.addEventListener('click', () => goTo(frame - 1));
  next.addEventListener('click', () => goTo(frame + 1));
  play.addEventListener('click', () => playing ? pause() : start());
  demo.querySelector('[data-replay]').addEventListener('click', () => start(true));
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  window.addEventListener('pagehide', pause);
  reducedMotion.addEventListener('change', () => {
    pause();
    render(frame, false, false);
  });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) pause();
    }, {threshold: 0}).observe(demo);
  }

  demo.querySelector('.pipeline-tabs').hidden = false;
  demo.querySelector('.pipeline-controls').hidden = false;
  demo.querySelector('[data-pipeline-fallback]').hidden = true;
  render(0, false, false);
  sizeScene();
  let resizeFrame;
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(sizeScene);
  });
  document.addEventListener('paimem:languagechange', () => {
    english = document.documentElement.lang === 'en';
    copy = copies[english ? 'en' : 'zh'];
    render(frame, false, true);
    sizeScene();
  });
  if (document.fonts) document.fonts.ready.then(sizeScene);
})();

// Offline harness improvement is a separate walkthrough from query-time retrieval.
(() => {
  'use strict';
  const demo = document.querySelector('[data-rsi]');
  if (!demo) return;
  let english = document.documentElement.lang === 'en';
  const tabs = [...demo.querySelectorAll('[data-rsi-step]')];
  const panels = [...demo.querySelectorAll('[data-rsi-panel]')];
  const scene = demo.querySelector('.rsi-scene');
  const previous = demo.querySelector('[data-rsi-previous]');
  const next = demo.querySelector('[data-rsi-next]');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let current = 0;

  function render(index, animate = true, announce = animate) {
    current = Math.max(0, Math.min(panels.length - 1, index));
    demo.classList.remove('is-transitioning');
    demo.dataset.rsiCurrent = String(current);
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === current));
      tab.tabIndex = i === current ? 0 : -1;
      tab.classList.toggle('is-complete', i < current);
      panels[i].hidden = i !== current;
    });
    previous.disabled = current === 0;
    next.textContent = current === panels.length - 1 ? (english ? 'Explore again ↻' : '再看一轮 ↻') : (english ? 'Next →' : '下一步 →');
    demo.querySelector('[data-rsi-position]').textContent = `0${current + 1} / 04`;
    if (announce) {
      const title = panels[current].querySelector('h3').textContent;
      demo.querySelector('[data-rsi-announcement]').textContent = english ? `Stage ${current + 1} of 4. ${title}` : `第 ${current + 1} 阶段，共 4 阶段。${title}`;
    }
    if (animate && !reducedMotion.matches) {
      void demo.offsetWidth;
      demo.classList.add('is-transitioning');
    }
  }

  function sizeScene() {
    demo.classList.remove('is-transitioning');
    scene.style.minHeight = '';
    if (!matchMedia('(min-width: 761px)').matches) return;
    let height = 0;
    panels.forEach((panel, i) => {
      panel.hidden = false;
      height = Math.max(height, panel.getBoundingClientRect().height);
      panel.hidden = i !== current;
    });
    scene.style.minHeight = `${Math.ceil(height)}px`;
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => render(index));
    tab.addEventListener('keydown', event => {
      let target;
      if (event.key === 'ArrowRight') target = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') target = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') target = 0;
      else if (event.key === 'End') target = tabs.length - 1;
      else return;
      event.preventDefault();
      render(target);
      tabs[target].focus();
    });
    panels[index].setAttribute('role', 'tabpanel');
    panels[index].setAttribute('aria-labelledby', tab.id);
    panels[index].tabIndex = 0;
  });
  previous.addEventListener('click', () => render(current - 1));
  next.addEventListener('click', () => render((current + 1) % panels.length));
  reducedMotion.addEventListener('change', () => demo.classList.remove('is-transitioning'));
  let resizeFrame;
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(sizeScene);
  });
  demo.classList.add('is-enhanced');
  demo.querySelector('.rsi-tabs').hidden = false;
  demo.querySelector('.rsi-controls').hidden = false;
  render(0, false);
  sizeScene();
  document.addEventListener('paimem:languagechange', () => {
    english = document.documentElement.lang === 'en';
    render(current, false, true);
    sizeScene();
  });
  if (document.fonts) document.fonts.ready.then(sizeScene);
})();
