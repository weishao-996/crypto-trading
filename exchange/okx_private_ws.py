"""
OKX 私有 WebSocket 封装

订阅 orders + positions 频道，实时获取：
- 订单成交价格、成交量、手续费 (orders)
- 持仓变化、已实现盈亏 (positions)

用于替代基于 signal_price / current_price 的估算记录，保证 trade_history.csv
与 OKX 模拟盘/实盘看到的实际盈亏一致。
"""
import asyncio
import json
import threading
import time
from typing import Optional, Dict, Callable, Any, List

try:
    from okx.websocket.WsPrivateAsync import WsPrivateAsync
    PRIVATE_WS_AVAILABLE = True
except ImportError:
    PRIVATE_WS_AVAILABLE = False

try:
    from websockets.exceptions import ConnectionClosedError
except ImportError:
    ConnectionClosedError = Exception


class OKXPrivateWSFeed:
    """
    基于 okx WsPrivateAsync 的私有 WebSocket 客户端。

    默认订阅：
    - orders: 订单状态及成交明细（成交价、成交量、手续费、pnl）
    - positions: 持仓快照及事件更新（avgPx、realizedPnl、upl 等）

    回调签名：
        on_order_fill(order: Dict, fills: List[Dict])
        on_position_update(position: Dict)
    """

    def __init__(self,
                 api_key: str,
                 secret: str,
                 passphrase: str,
                 inst_id: str,
                 simulated: bool = True,
                 proxy: Optional[str] = None,
                 on_order_fill: Optional[Callable[[Dict, List[Dict]], None]] = None,
                 on_position_update: Optional[Callable[[Dict], None]] = None):
        self.api_key = api_key
        self.secret = secret
        self.passphrase = passphrase
        self.inst_id = inst_id
        self.simulated = simulated
        self.proxy = proxy
        self.on_order_fill = on_order_fill
        self.on_position_update = on_position_update

        self.ws: Optional[WsPrivateAsync] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False
        self._connected = False
        self._connected_event = threading.Event()

        # 状态缓存（线程安全）
        self._lock = threading.Lock()
        self._latest_position: Optional[Dict] = None
        self._order_fills: Dict[str, Dict[str, Any]] = {}  # ordId -> {avgPx, accFillSz, fee, pnl, state, side, posSide, fills}

    # ------------------------------------------------------------------
    # 公共查询接口
    # ------------------------------------------------------------------
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def get_latest_position(self) -> Optional[Dict]:
        with self._lock:
            return self._latest_position.copy() if self._latest_position else None

    def clear_position_cache(self):
        """清空持仓缓存，通常在 REST 验证发现 WebSocket 缓存已过期时调用"""
        with self._lock:
            self._latest_position = None

    def get_order_summary(self, order_id: str) -> Optional[Dict]:
        """获取某个订单的累计成交摘要（深拷贝）"""
        with self._lock:
            return self._order_fills.get(order_id, {}).copy()

    def get_all_fills(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: v.copy() for k, v in self._order_fills.items()}

    def wait_for_connection(self, timeout: float = 15.0) -> bool:
        return self._connected_event.wait(timeout)

    # ------------------------------------------------------------------
    # 消息处理
    # ------------------------------------------------------------------
    def _on_message(self, message):
        try:
            data = message if isinstance(message, dict) else json.loads(message)

            # 订阅/取消订阅/错误事件
            if 'event' in data:
                event = data.get('event')
                arg = data.get('arg', {})
                if event == 'subscribe':
                    print(f"[Private-WS] 订阅成功: {arg}")
                    if arg.get('channel') in ('orders', 'positions'):
                        with self._lock:
                            self._connected = True
                        self._connected_event.set()
                elif event == 'error':
                    print(f"[Private-WS] 订阅错误: {data}")
                elif event == 'unsubscribe':
                    print(f"[Private-WS] 已取消订阅: {arg}")
                return

            # 业务数据推送
            channel = data.get('arg', {}).get('channel')
            payload_list = data.get('data', [])
            if channel == 'orders':
                self._handle_orders(payload_list)
            elif channel == 'positions':
                self._handle_positions(payload_list)
        except Exception as e:
            print(f"[Private-WS] 消息处理异常: {e}, raw={message}")

    def _handle_orders(self, orders: List[Dict]):
        """处理 orders 频道推送，聚合同一订单的成交"""
        notified = []
        for order in orders:
            ord_id = order.get('ordId')
            if not ord_id:
                continue

            # 只关心当前交易对
            inst_id = order.get('instId', '')
            if inst_id and inst_id != self.inst_id:
                continue

            state = order.get('state', '')
            side = order.get('side', '')
            pos_side = order.get('posSide', '')
            avg_px = self._float_or_none(order.get('avgPx'))
            acc_fill_sz = self._float_or_none(order.get('accFillSz'))
            fee = self._float_or_none(order.get('fee'))
            pnl = self._float_or_none(order.get('pnl'))
            fill_px = self._float_or_none(order.get('fillPx'))
            fill_sz = self._float_or_none(order.get('fillSz'))
            fee_ccy = order.get('feeCcy', '')
            u_time = order.get('uTime', '')

            with self._lock:
                summary = self._order_fills.setdefault(ord_id, {
                    'ordId': ord_id,
                    'instId': inst_id,
                    'side': side,
                    'posSide': pos_side,
                    'state': state,
                    'avgPx': avg_px,
                    'accFillSz': acc_fill_sz,
                    'fee': fee,
                    'pnl': pnl,
                    'feeCcy': fee_ccy,
                    'fills': [],
                    'lastUpdate': u_time,
                })

                # 更新摘要（若推送里包含更完整字段）
                if side:
                    summary['side'] = side
                if pos_side:
                    summary['posSide'] = pos_side
                if state:
                    summary['state'] = state
                if avg_px is not None:
                    summary['avgPx'] = avg_px
                if acc_fill_sz is not None:
                    summary['accFillSz'] = acc_fill_sz
                if fee is not None:
                    summary['fee'] = fee
                if pnl is not None:
                    summary['pnl'] = pnl
                if fee_ccy:
                    summary['feeCcy'] = fee_ccy
                if u_time:
                    summary['lastUpdate'] = u_time

                # 记录本次 fill
                if fill_sz and fill_px:
                    fill_record = {
                        'px': fill_px,
                        'sz': fill_sz,
                        'fee': fee,
                        'pnl': pnl,
                        'uTime': u_time,
                    }
                    # 避免重复：同一 uTime + px + sz 视为同一次 fill
                    exists = any(
                        f['uTime'] == u_time and f['px'] == fill_px and f['sz'] == fill_sz
                        for f in summary['fills']
                    )
                    if not exists:
                        summary['fills'].append(fill_record)
                        notified.append((summary.copy(), summary['fills'].copy()))

        # 回调到业务层
        if self.on_order_fill and notified:
            for summary, fills in notified:
                try:
                    self.on_order_fill(summary, fills)
                except Exception as e:
                    print(f"[Private-WS] on_order_fill 回调异常: {e}")

    def _handle_positions(self, positions: List[Dict]):
        """处理 positions 频道推送，保留当前交易对的最新持仓"""
        for pos in positions:
            inst_id = pos.get('instId', '')
            if inst_id and inst_id != self.inst_id:
                continue
            # 给缓存打时间戳，供上层判断新鲜度
            pos['_ts'] = time.time()
            with self._lock:
                self._latest_position = pos
            if self.on_position_update:
                try:
                    self.on_position_update(pos)
                except Exception as e:
                    print(f"[Private-WS] on_position_update 回调异常: {e}")

    @staticmethod
    def _float_or_none(value):
        if value is None or value == '':
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # 运行控制
    # ------------------------------------------------------------------
    async def _run(self):
        url = (
            "wss://wspap.okx.com:8443/ws/v5/private?brokerId=9999"
            if self.simulated else
            "wss://ws.okx.com:8443/ws/v5/private"
        )
        env_name = "模拟盘/演示环境 (wspap)" if self.simulated else "实盘环境 (ws.okx.com)"
        # 注意：WsPrivateAsync 不接受 proxy 参数，如需代理请设置 HTTP_PROXY/HTTPS_PROXY 环境变量
        self.ws = WsPrivateAsync(
            apiKey=self.api_key,
            passphrase=self.passphrase,
            secretKey=self.secret,
            url=url,
            useServerTime=False,
        )
        try:
            await self.ws.start()
        except ConnectionClosedError as e:
            self._handle_login_error(e, env_name)
            return
        except Exception as e:
            print(f"[Private-WS] 连接失败: {e}")
            return

        args = [
            # orders 频道在部分环境（如演示盘）不支持带 instId 的精确订阅，
            # 改为按 instType 订阅后在回调里过滤当前交易对
            {'channel': 'orders', 'instType': 'SWAP'},
            {'channel': 'positions', 'instType': 'SWAP', 'instId': self.inst_id},
        ]
        try:
            await self.ws.subscribe(args, callback=self._on_message)
        except ConnectionClosedError as e:
            self._handle_login_error(e, env_name)
            return
        except Exception as e:
            print(f"[Private-WS] 订阅失败: {e}")
            return

        print(f"[Private-WS] 已订阅 orders / positions ({self.inst_id})")

        while self._running:
            await asyncio.sleep(1)

        try:
            await self.ws.stop()
        except Exception as e:
            print(f"[Private-WS] 关闭连接时出错: {e}")

    def _handle_login_error(self, exc: Exception, env_name: str):
        """统一处理登录/认证失败，给出可操作的提示"""
        print(f"\n[Private-WS] 登录失败: {exc}")
        print(f"[Private-WS] 当前连接环境: {env_name}")
        print("[Private-WS] 错误原因: APIKey 与当前环境不匹配")
        print("[Private-WS] 解决方法:")
        if self.simulated:
            print("  1. 若使用的是实盘 API Key，请改用 --live 模式连接实盘环境")
            print("  2. 若需使用模拟盘，请在 OKX 演示交易环境生成对应的 Demo API Key")
            print("  3. 如不需要成交实时推送，可添加 --no-private-ws 跳过私有 WebSocket")
        else:
            print("  1. 确认 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE 为实盘凭证")
            print("  2. 检查 API Key 是否过期或被删除")
            print("  3. 检查 API Key 是否绑定了固定 IP，而当前 IP 不在白名单")
            print("  4. 如不需要成交实时推送，可添加 --no-private-ws 跳过私有 WebSocket")
        print()
        with self._lock:
            self._connected = False

    def _start_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run())
        except ConnectionClosedError:
            # _run() 已输出友好提示，这里不再打印堆栈
            pass
        except Exception as e:
            print(f"[Private-WS] 事件循环异常: {e}")
        finally:
            with self._lock:
                self._connected = False
                # 连接退出时清空缓存，避免重连后使用旧数据
                self._latest_position = None
            try:
                pending = asyncio.all_tasks(self._loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            try:
                self._loop.close()
            except Exception:
                pass

    def start(self) -> bool:
        if not PRIVATE_WS_AVAILABLE:
            print("[Private-WS] okx WsPrivateAsync 不可用，无法启动私有 WebSocket")
            return False
        if self._running:
            print("[Private-WS] 已在运行")
            return True

        self._running = True
        self._connected_event.clear()
        # 每次启动/重连时清空旧缓存，等待新的 positions snapshot
        with self._lock:
            self._latest_position = None
            self._order_fills.clear()
        self._thread = threading.Thread(
            target=self._start_loop,
            daemon=True,
            name="OKX-Private-WS"
        )
        self._thread.start()
        print("[Private-WS] 正在连接 OKX 私有 WebSocket...")
        return True

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        print("[Private-WS] 已断开")
