"""Render the reference floor plan as a dashboard-compatible PNG."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

output = Path(__file__).with_name("building-floor-plan.png")
image = Image.new("RGB", (1310, 740), "#0c1525")
draw = ImageDraw.Draw(image)
for box in [(128, 66, 399, 272), (487, 66, 758, 272), (814, 66, 1257, 272), (128, 477, 399, 684), (487, 477, 758, 684), (814, 477, 1257, 684)]:
    draw.rectangle(box, fill="#202f42")
draw.rectangle((128, 272, 1257, 477), fill="#162438")
walls = [[(128,684),(128,66),(399,66),(399,272)],[(487,272),(487,66),(758,66),(758,272)],[(814,272),(814,66),(1257,66),(1257,684),(814,684),(814,477)],[(758,477),(758,684),(487,684),(487,477)],[(399,477),(399,684),(128,684)]]
for line in walls:
    draw.line(line, fill="#a5b7c9", width=5, joint="curve")
for y in (272, 477):
    for left, right in [(128,202),(319,563),(680,864),(944,1140),(1220,1257)]:
        draw.line((left,y,right,y), fill="#a5b7c9", width=5)
font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 25)
small = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 16)
for x,y,label in [(264,100,"Washroom"),(623,100,"Room 3"),(1035,100,"AI & ML LAB"),(264,640,"Room 1"),(623,640,"Room 2"),(1035,640,"VC Hall")]:
    draw.text((x,y),label,font=font,fill="#e4edf5",anchor="mm")
draw.text((690,380),"C O R R I D O R",font=small,fill="#8ea5ba",anchor="mm")
for x,y,tx,ty,label in [(143,669,165,658,"CAM 1"),(143,463,165,450,"CAM 2"),(1242,375,1158,350,"CAM 3")]:
    draw.ellipse((x-12,y-12,x+12,y+12),fill="#38bdf8",outline="#0c1525",width=4)
    draw.text((tx,ty),label,font=small,fill="#bae6fd")
image.save(output)
