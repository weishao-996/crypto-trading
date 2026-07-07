"""
OKX 模拟盘账户诊断脚本
运行前在项目根目录创建 .env 文件：
    OKX_API_KEY=你的Key
    OKX_SECRET=你的Secret
    OKX_PASSPHRASE=你的Passphrase
    OKX_PROXY=http://127.0.0.1:7892  # 不需要代理可省略
"""
import os
from dotenv import load_dotenv
from okx.Account import AccountAPI
from okx.MarketData import MarketAPI

# 从 .env 文件加载环境变量
load_dotenv()

API_KEY = os.getenv('OKX_API_KEY', '')
SECRET = os.getenv('OKX_SECRET', '')
PASSPHRASE = os.getenv('OKX_PASSPHRASE', '')
PROXY = os.getenv('OKX_PROXY')

if not API_KEY or not SECRET or not PASSPHRASE:
    print("错误：请先设置 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE 环境变量")
    exit(1)

account = AccountAPI(API_KEY, SECRET, PASSPHRASE, flag='1', proxy=PROXY)
market = MarketAPI(API_KEY, SECRET, PASSPHRASE, flag='1', proxy=PROXY)

print("=" * 70)
print("1. 账户余额 (get_account_balance)")
resp = account.get_account_balance()
print(f"code: {resp.get('code')}, msg: {resp.get('msg', '')}")
if resp.get('code') == '0':
    details = resp.get('data', [{}])[0].get('details', [])
    if not details:
        print("  无余额数据")
    for detail in details:
        ccy = detail.get('ccy')
        eq = detail.get('eq', '0')
        avail_eq = detail.get('availEq', '0')
        frozen_bal = detail.get('frozenBal', '0')
        print(f"  币种: {ccy:<5} 总权益: {eq:>15}  可用: {avail_eq:>15}  冻结: {frozen_bal:>15}")

print("\n" + "=" * 70)
print("2. 当前持仓 (get_positions ETH-USDT-SWAP)")
resp2 = account.get_positions(instId='ETH-USDT-SWAP')
print(f"code: {resp2.get('code')}, msg: {resp2.get('msg', '')}")
positions = resp2.get('data', [])
if not positions:
    print("  无持仓")
for pos in positions:
    pos_amt = pos.get('pos', '0')
    if float(pos_amt) != 0:
        print(f"  仓位: {pos_amt}  均价: {pos.get('avgPx', '0')}  未实现盈亏: {pos.get('upl', '0')}")
    else:
        print(f"  零仓位记录: {pos}")

print("\n" + "=" * 70)
print("3. 账户配置 (get_account_config)")
resp3 = account.get_account_config()
print(f"code: {resp3.get('code')}, msg: {resp3.get('msg', '')}")
if resp3.get('code') == '0':
    cfg = resp3.get('data', [{}])[0]
    for k in ['acctLv', 'autoLoan', 'greeksType', 'level', 'levelTmp', 'posMode', 'spotRoleType']:
        if k in cfg:
            print(f"  {k}: {cfg[k]}")

print("\n" + "=" * 70)
print("4. 最新价格")
resp4 = market.get_ticker(instId='ETH-USDT-SWAP')
if resp4.get('code') == '0':
    price = resp4.get('data', [{}])[0].get('last')
    print(f"  ETH-USDT-SWAP 最新价: {price}")
