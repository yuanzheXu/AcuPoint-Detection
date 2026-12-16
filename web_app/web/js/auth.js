/* Login state, role guard and account page. Loaded before app.js. */
const Auth = {
  user: null,
  ready: false,

  async load() {
    try {
      const r = await fetch('api/me', { cache: 'no-store' });
      const j = await r.json();
      this.user = j.user || null;
    } catch (err) {
      this.user = null;
    }
    this.ready = true;
    this.updateUI();
    return this.user;
  },

  async login(username, password) {
    const r = await fetch('api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) return { ok: false, error: j.detail || '登录失败' };
    this.user = j.user;
    this.updateUI();
    return { ok: true, user: j.user };
  },

  async logout() {
    try { await fetch('api/logout', { method: 'POST' }); } catch (err) { /* ignore */ }
    this.user = null;
    this.updateUI();
  },

  async changePassword(oldPassword, newPassword) {
    const r = await fetch('api/password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ old_password: oldPassword, new_password: newPassword }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) return { ok: false, error: j.detail || '修改失败' };
    return { ok: true };
  },

  isAdmin() { return this.user?.role === 'admin'; },

  homeFor() { return this.isAdmin() ? '#/admin/overview' : '#/user/demo'; },

  can(hash) {
    if (!hash) return false;
    if (hash.startsWith('#/admin')) return this.isAdmin();
    if (hash.startsWith('#/user') || hash === '#/account') return !!this.user;
    return true;
  },

  remember() {
    if (location.hash && !location.hash.startsWith('#/login')) {
      sessionStorage.setItem('acu_next', location.hash);
    }
  },

  takeNext() {
    const next = sessionStorage.getItem('acu_next');
    sessionStorage.removeItem('acu_next');
    return next;
  },

  toLogin() {
    this.remember();
    if (location.hash !== '#/login') location.hash = '#/login';
  },

  signedIn(user) {
    this.user = user;
    this.updateUI();
  },

  updateUI() {
    const user = this.user;
    const admin = this.isAdmin();

    const box = document.getElementById('authBox');
    if (box) {
      if (user) {
        box.innerHTML = `<a class="auth-user" href="#/account" title="账户设置">${esc(user.username)}</a>
          <button class="btn btn-ghost btn-sm" id="authLogout" type="button">退出</button>`;
      } else {
        box.innerHTML = '<a class="btn btn-ghost btn-sm" href="#/login">登录</a>';
      }
      document.getElementById('authLogout')?.addEventListener('click', () => this.doLogout());
    }

    const nav = document.getElementById('mainNav');
    if (nav) {
      let group = document.getElementById('navAuth');
      if (!group) {
        group = document.createElement('div');
        group.id = 'navAuth';
        group.className = 'nav-auth';
        nav.appendChild(group);
      }
      group.innerHTML = user
        ? `<a href="#/account">账户 · ${esc(user.username)}</a><a href="#" id="navLogout">退出登录</a>`
        : '<a href="#/login">登录</a>';
      document.getElementById('navLogout')?.addEventListener('click', (e) => {
        e.preventDefault();
        this.doLogout();
      });
    }

    // 管理平台入口只给管理员；未登录和普通用户都不显示（登录后管理员自动出现）
    const hideAdmin = !admin;
    document.querySelectorAll('[data-admin-only]').forEach((el) => {
      el.style.display = hideAdmin ? 'none' : '';
    });
    const grid = document.querySelector('.portal-grid');
    if (grid) grid.classList.toggle('single', hideAdmin);
    const engine = document.getElementById('engineState');
    if (engine) engine.style.display = admin ? '' : 'none';
  },

  async doLogout() {
    await this.logout();
    location.hash = '#/home';
    if (window.toast) toast('已退出登录');
  },
};

function renderLogin() {
  const err = document.getElementById('loginError');
  if (err) { err.hidden = true; err.textContent = ''; }
  if (Auth.user) {
    location.hash = Auth.homeFor();
    return;
  }
  document.getElementById('loginUser')?.focus();
}

function renderAccount() {
  if (!Auth.user) return;
  const name = document.getElementById('acctUser');
  const role = document.getElementById('acctRole');
  if (name) name.textContent = Auth.user.username;
  if (role) role.textContent = Auth.isAdmin() ? '管理员' : '普通用户';
  const err = document.getElementById('passError');
  const ok = document.getElementById('passOk');
  if (err) err.hidden = true;
  if (ok) ok.hidden = true;
}

document.getElementById('loginForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const user = document.getElementById('loginUser').value.trim();
  const pass = document.getElementById('loginPass').value;
  const err = document.getElementById('loginError');
  const btn = e.target.querySelector('button[type="submit"]');
  err.hidden = true;
  btn.disabled = true;
  btn.textContent = '正在登录…';
  const res = await Auth.login(user, pass);
  btn.disabled = false;
  btn.textContent = '登录';
  if (!res.ok) {
    err.textContent = res.error;
    err.hidden = false;
    return;
  }
  const next = Auth.takeNext();
  const target = next && Auth.can(next) ? next : Auth.homeFor();
  location.hash = target;
  if (window.toast) toast(`已登录 · ${res.user.username}`);
});

document.getElementById('passwordForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const oldPass = document.getElementById('passOld').value;
  const p1 = document.getElementById('passNew').value;
  const p2 = document.getElementById('passNew2').value;
  const err = document.getElementById('passError');
  const ok = document.getElementById('passOk');
  const btn = e.target.querySelector('button[type="submit"]');
  err.hidden = true;
  ok.hidden = true;
  if (p1 !== p2) {
    err.textContent = '两次输入的新密码不一致';
    err.hidden = false;
    return;
  }
  btn.disabled = true;
  btn.textContent = '正在保存…';
  const res = await Auth.changePassword(oldPass, p1);
  btn.disabled = false;
  btn.textContent = '修改密码';
  if (!res.ok) {
    err.textContent = res.error;
    err.hidden = false;
    return;
  }
  e.target.reset();
  ok.textContent = '密码已修改，其他设备上的登录会失效。';
  ok.hidden = false;
});
