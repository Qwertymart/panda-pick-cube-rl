"""Рисует графики из экспортированных CSV. Запуск: python charts.py"""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent / "results"
names = ["База · 200", "Масштаб · 100", "box_target ×5", "robot_target_qpos ×100",
         "gripper_box ×2", "База · ещё 300"]
colors = ["#245596", "#607281", "#B1561A", "#7353AD", "#00766E", "#087562"]
ink, mute, grid = "#152e41", "#435a6a", "#d9e3eb"


def rows(name):
    with (out / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def label(x, y, string, size=25, color=ink, bold=False, anchor="lm"):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw.text((x, y), string, fill=color, font=font, anchor=anchor)


runs = rows("summary.csv")
points = rows("rewards.csv")
image = Image.new("RGB", (1510, 917), "white")
draw = ImageDraw.Draw(image)
for j, run in enumerate(runs):
    x, y = 93 + 756*(j%2), 66 + 305*(j//2)
    lo = 200 if j == 5 else 0
    hi = int(run["iterations"])
    top = [800, 800, 800, 5000, 1200, 1200][j]
    label(x-72, y-36, names[j], 27, colors[j], True)
    vals = [(int(r["iteration"]), float(r["mean_reward"])) for r in points if r["run"] == run["run"]]
    for v in (0, top//2, top):
        yy = y + 185 - v/top*185
        draw.line((x, yy, x+620, yy), fill=grid, width=2)
        label(x-12, yy, str(v), 21, mute, anchor="rm")
    for step in (lo, (lo+hi)//2, hi):
        label(x+(step-lo)/(hi-lo)*620, y+211, str(step), 22, mute, anchor="mm")
    draw.line([(x+(i-lo)/(hi-lo)*620, y+185-v/top*185) for i,v in vals],fill=colors[j],width=4)
image.save(out/"training.png")
image = Image.new("RGB", (1510, 500), "white")
draw = ImageDraw.Draw(image)
end = [r for r in rows("episodes.csv") if r["run"]=="baseline_500"]
for v in [0,5,10,15]:
    y=406-v*24
    draw.line((84,y,1472,y),fill=ink if v==5 else grid,width=3)
    label(64,y,str(v),24,mute,anchor="rm")
label(85,26,"Расстояние до цели, см",26,ink,True)
label(1470,26,"Успех < 5 см",25,ink,True,"rm")
for i,ep in enumerate(end):
    x=158+i*138
    val=float(ep["distance_m"])*100
    c="#00776C" if ep["success"]=="True" else "#B04B1D"
    draw.rectangle((x-39,406-val*24,x+39,406),fill=c)
    label(x,382-val*24 if val < 4.1 or val > 5 else 357-val*24,f"{val:.2f}".replace(".",","),24,c,True,"mm")
    label(x,438,str(i+1),24,mute,anchor="mm")
label(765,478,"Номер эпизода",24,mute,anchor="mm")
image.save(out/"distance.png")

# Два измерения на одной стандартной конфигурации среды.
image = Image.new("RGB", (1570,580), "white")
draw = ImageDraw.Draw(image)
label(26,41,'Модель',25,ink,True)
label(397,41,'Награда на проверке',25,ink,True)
label(1030,41,'Успешные эпизоды из 10',25,ink,True)
for i, row in enumerate(rows("summary.csv")):
    y = 109+i*78
    if i == 5:
        draw.line((22,y-42,1548,y-42),fill='#B7C7CA',width=2)
    label(25,y,row['run'],26,ink,i==5)
    value = float(row['eval_reward'])
    draw.rectangle((400,y-14,400+455*value/1400,y+14),fill='#006E66' if i==5 else '#31629D')
    label(967,y,f'{value:.2f}'.replace('.',','),25,ink,True,'rm')
    successes = int(row['successes'])
    for j in range(10):
        x = 1033+41*j
        draw.rounded_rectangle((x,y-15,x+32,y+15),4,fill='#007B70' if j<successes else '#E1E9EF')
    label(1540,y,f'{successes}/10',25,ink,True,'rm')
label(25,558,'Одинаковые веса награды при проверке  ·  10 эпизодов на каждую модель  ·  порог успеха менее 5 см',22,'#486276')
image.save(out/'comparison.png')
