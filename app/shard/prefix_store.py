"""分片落盘前缀存储。

分片重启后须从落盘状态恢复已同步的前缀，不逐词重读历史。本模块负责：

- 原子写状态文件（写临时文件再 os.replace，避免半截文件）；
- 加载时做结构校验，损坏文件按“无已确认前缀”处理并备份，不阻塞启动；
- 提供全量（提示词）与增量（每步至多一个新词号）两种同步，
  同一位置重复同步同一词号为幂等 no-op，绝不重复加权。

状态文件格式（JSON）：
  {"version": 1, "epoch": 0, "prefix": [词号, ...]}
"""
from __future__ import annotations

import hashlib
import json
import os


def prefix_hash(prefix) -> str:
    """已确认前缀的内容指纹（sha256 截断 12 hex / 48 bit，省通信额度）。

    供协调端核对分片重启后恢复的前缀是否与预期一致；截断后碰撞概率
    对本演练规模可忽略，且仍有 epoch/长度双重核对兜底。
    """
    return hashlib.sha256(
        json.dumps(list(prefix), separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]


class PrefixError(ValueError):
    """前缀同步请求非法（缺口、位置越界、词号不符等）。"""


class PrefixStore:
    VERSION = 1

    def __init__(self, state_dir: str, state_name: str = "prefix_state.json"):
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, state_name)
        self.epoch = None
        self.prefix = []
        self._load()

    # ---------- 落盘 ----------

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("version") != self.VERSION:
                raise ValueError("版本不符或非对象")
            epoch = data["epoch"]
            prefix = data["prefix"]
            if epoch is not None and not isinstance(epoch, int):
                raise ValueError("epoch 须为整数或 null")
            if not isinstance(prefix, list) or any(
                    isinstance(t, bool) or not isinstance(t, int) for t in prefix):
                raise ValueError("prefix 须为整数数组")
            self.epoch = epoch
            self.prefix = list(prefix)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            # 损坏不阻塞启动：备份后按无前缀处理（协调端随后按协议重新全量同步）
            self.epoch, self.prefix = None, []
            try:
                os.replace(self.path, self.path + ".corrupt")
            except OSError:
                pass
            self._corrupt_reason = str(exc)

    def _persist(self):
        os.makedirs(self.state_dir, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": self.VERSION, "epoch": self.epoch,
                       "prefix": self.prefix}, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)  # 原子替换，重启看到的只会是完整状态

    # ---------- 同步 ----------

    def sync(self, mode: str, epoch: int, prefix=None, token=None, pos=None):
        """全量（full）或增量（incr）同步，返回 (epoch, prefix_len, hash)。

        full：新序列首次同步，整体替换为调用方给的提示词前缀。
        incr：同序列下在位置 pos 追加一个新词号（pos 应为当前前缀长度）；
              同位置同词号重放为幂等 no-op，不重复加权。
        """
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise PrefixError("epoch 必须是非负整数")
        if mode == "full":
            if not isinstance(prefix, list) or any(
                    isinstance(t, bool) or not isinstance(t, int) for t in prefix):
                raise PrefixError("full 同步须给整数词号数组 prefix")
            self.epoch = epoch
            self.prefix = list(prefix)
            self._persist()
        elif mode == "incr":
            if isinstance(token, bool) or not isinstance(token, int):
                raise PrefixError("incr 同步须给整数 token")
            if not isinstance(pos, int) or isinstance(pos, bool) or pos < 0:
                raise PrefixError("incr 同步须给非负整数 pos")
            if self.epoch is None:
                # 无落盘前缀就不允许跳词号补同步：防止逐词重读历史
                raise PrefixError("本片尚无已确认前缀，须先由协调端全量同步提示词")
            if epoch != self.epoch:
                raise PrefixError(
                    f"epoch 不符：本片 {self.epoch}，请求 {epoch}（新序列须先 full 同步）")
            if pos < len(self.prefix):
                # 同一位置重放：词号一致才幂等放行，绝不重复加权；不一致即冲突
                if self.prefix[pos] != token:
                    raise PrefixError(
                        f"位置 {pos} 已确认词号 {self.prefix[pos]}，与重放 {token} 冲突")
            elif pos == len(self.prefix):
                self.prefix.append(token)  # 位置即追加前长度，天然一一对应
                self._persist()
            else:
                # pos 超前：存在缺口，拒绝跳词号补历史
                raise PrefixError(
                    f"位置 {pos} 超前于本片前缀长度 {len(self.prefix)}，存在缺口")
        else:
            raise PrefixError(f"未知同步模式 {mode!r}，仅支持 full/incr")
        return self.epoch, len(self.prefix), prefix_hash(self.prefix)

    def ensure(self, epoch: int, length: int):
        """核对本片已确认前缀是否为 (epoch, length)；不符抛 PrefixError。"""
        if self.epoch != epoch:
            raise PrefixError(
                f"epoch 不符：本片 {self.epoch}，协调端 {epoch}，须先同步")
        if len(self.prefix) != length:
            raise PrefixError(
                f"前缀长度不符：本片 {len(self.prefix)}，需要 {length}，须先同步")

    def reset(self):
        """管理端重置：清空已确认前缀（热替换参数组后使用）。"""
        self.epoch, self.prefix = None, []
        self._persist()

    def view(self):
        return {"epoch": self.epoch, "prefix_len": len(self.prefix),
                "hash": prefix_hash(self.prefix) if self.prefix is not None else ""}
