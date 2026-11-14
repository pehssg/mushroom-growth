"""
무게 환산식 계수(a, b) 구하기
사용법: 앱에서 내보낸 CSV의 '실측무게_g' 칸에 갓별 실측 무게를 채운 뒤
        python fit_weight_formula.py 측정값.csv
결과로 나온 a, b를 앱의 설정 > 무게 환산식에 입력합니다.
식: 무게(g) = a x 기준값^b  (기준값 = 갓 면적 mm² 또는 등가 직경 mm)
"""
import csv, math, sys

def fit(xs, ys):
    lx = [math.log(x) for x in xs]; ly = [math.log(y) for y in ys]
    n = len(lx); mx = sum(lx) / n; my = sum(ly) / n
    sxx = sum((x - mx) ** 2 for x in lx); sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    b = sxy / sxx; a = math.exp(my - b * mx)
    pred = [a * x ** b for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred)); ss_tot = sum((y - sum(ys) / n) ** 2 for y in ys)
    mape = sum(abs(y - p) / y for y, p in zip(ys, pred)) / n * 100
    return a, b, 1 - ss_res / ss_tot, mape

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
area, diam, w = [], [], []
for r in rows:
    try:
        g = float(r["실측무게_g"]); A = float(r["면적_mm2"]); D = float(r["등가직경_mm"])
    except (ValueError, KeyError):
        continue
    if r.get("측정 제외") == "Y" or g <= 0 or A <= 0:
        continue
    area.append(A); diam.append(D); w.append(g)

if len(w) < 10:
    sys.exit(f"실측 무게가 있는 갓이 {len(w)}개뿐입니다. 크기별로 고르게 최소 30개 이상 권장합니다.")

print(f"사용한 갓: {len(w)}개")
for name, xs in (("갓 면적 (mm²)", area), ("등가 직경 (mm)", diam)):
    a, b, r2, mape = fit(xs, w)
    print(f"[{name}]  a = {a:.6g}   b = {b:.4f}   R² = {r2:.3f}   평균 오차율 = {mape:.1f}%")
print("R²가 높고 오차율이 낮은 쪽을 기준값으로 선택하세요.")
