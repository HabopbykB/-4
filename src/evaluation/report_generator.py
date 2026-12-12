"""Отчёт PDF и Markdown из фактических результатов, без ручной подстановки метрик."""
import argparse
import csv
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from config import RESULTS_DIR, TASKS
from src.models.cnn_models import NAMES, build, parameter_count

TITLES = {'binary':'Бинарная классификация', 'multiclass_cat':'Многоклассовая классификация (категориальные метки)', 'multiclass_onehot':'Многоклассовая классификация (one-hot)', 'multilabel':'Многометочная классификация'}
EXPLANATIONS = {
'KNN':'Метод опирается на расстояния между компактными признаками; сходство цвета и границ не всегда означает сходство объектов.',
'SVM':'RBF-ядро формирует нелинейную границу в пространстве признаков; качество зависит от C, gamma и информативности признаков.',
'DecisionTree':'Одиночное дерево строит пороговые правила; глубокие деревья могут подстраиваться под шум, мелкие — недообучаться.',
'RandomForest':'Усреднение деревьев на случайных подвыборках уменьшает дисперсию, но не восстанавливает утраченную при предобработке информацию.',
'Bagging':'Бутстреп и голосование деревьев снижают нестабильность одиночного дерева; предел качества определяется базовыми признаками.',
'GradientBoosting':'Последовательное добавление деревьев уменьшает ошибку предыдущих этапов; число итераций и скорость обучения влияют на сложность.',
'CNN_SingleConv':'Одна свёртка выделяет локальные признаки; крупный полносвязный слой увеличивает число параметров и риск переобучения.',
'CNN_MultiConv':'Несколько свёрток извлекают признаки разных уровней; stride уменьшает пространственное разрешение.',
'CNN_Pool_BN':'Pooling уменьшает разрешение и чувствительность к небольшим смещениям, BatchNorm стабилизирует обучение, Dropout ограничивает переобучение.'}


def register_fonts():
    win=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    pairs=[(win/'times.ttf',win/'timesbd.ttf'),(Path('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf')),(Path('/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf')),(Path('/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf')),(Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf'),Path('/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf'))]
    for normal,bold in pairs:
        if normal.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont('Report',str(normal))); pdfmetrics.registerFont(TTFont('ReportBold',str(bold))); return
    raise RuntimeError('Для PDF требуется Times New Roman, Liberation Serif или DejaVu Serif.')


def generate(output=RESULTS_DIR, draft=False, pdf_path=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if draft:
        rows=[]; info={}
    else:
        with (output/'summary_metrics.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        info=json.loads((output/'run_info.json').read_text(encoding='utf-8'))
    register_fonts()
    pdf_path=Path(pdf_path or output/'Kachukov_Lab4_Report.pdf')
    st={
        'body':ParagraphStyle('body',fontName='Report',fontSize=12,leading=15,alignment=TA_JUSTIFY,spaceAfter=7),
        'heading':ParagraphStyle('heading',fontName='ReportBold',fontSize=15,leading=18,spaceAfter=9,spaceBefore=5,keepWithNext=True),
        'sub':ParagraphStyle('sub',fontName='ReportBold',fontSize=12.5,leading=15,spaceAfter=6,spaceBefore=5,keepWithNext=True),
        'center':ParagraphStyle('center',fontName='Report',fontSize=12,leading=15,alignment=TA_CENTER,spaceAfter=7),
        'cover':ParagraphStyle('cover',fontName='ReportBold',fontSize=15,leading=19,alignment=TA_CENTER,spaceAfter=8),
        'cell':ParagraphStyle('cell',fontName='Report',fontSize=9.6,leading=11.6,alignment=TA_LEFT),
        'cap':ParagraphStyle('cap',fontName='Report',fontSize=10.5,leading=13,alignment=TA_CENTER,spaceAfter=8),
    }
    story=[]; md=['# Лабораторная работа № 4. Вариант 2','']
    def p(s, style='body'):
        story.append(Paragraph(escape(str(s)),st[style]));
        if style in ('body','heading','sub'): md.append(('## ' if style=='heading' else '### ' if style=='sub' else '')+str(s)+'\n')
    def h(s): p(s,'heading')
    def sub(s): p(s,'sub')
    def page(): story.append(PageBreak())
    def gap(n): story.append(Spacer(1,n*mm))
    def table(data,widths,highlight=None):
        t=Table([[Paragraph(escape(str(c)),st['cell']) for c in r] for r in data],colWidths=[w*mm for w in widths],repeatRows=1,hAlign='LEFT')
        cmds=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5e9ef')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#aeb5bf')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]
        if highlight:
            for i,c in highlight: cmds.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor(c)))
        t.setStyle(TableStyle(cmds)); story.append(t); gap(3)
        md.extend(['| '+' | '.join(map(str,data[0]))+' |','| '+' | '.join('---' for _ in data[0])+' |']+['| '+' | '.join(map(str,r))+' |' for r in data[1:]]+[''])
    figure=0
    def image(path,caption,maxh=90,w=165):
        nonlocal figure
        if not path.exists(): return
        figure+=1
        im=Image(str(path)); scale=min(w*mm/im.imageWidth,maxh*mm/im.imageHeight); im.drawWidth=im.imageWidth*scale; im.drawHeight=im.imageHeight*scale; im.hAlign='CENTER'; story.append(im)
        p(f'Рисунок {figure} — {caption}','cap')
        md.append(f'![{caption}]({path.relative_to(output).as_posix()})\n')
    p('МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ','center')
    p('ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ','center')
    p('«ДОНСКОЙ ГОСУДАРСТВЕННЫЙ ТЕХНИЧЕСКИЙ УНИВЕРСИТЕТ»','cover'); gap(27)
    p('ЛАБОРАТОРНАЯ РАБОТА № 4','cover'); p('по дисциплине «Машинное обучение»','center'); gap(5)
    p('на тему «Классификация. Свёрточные нейронные сети. Компьютерное зрение»','cover'); p('Вариант 2','cover'); gap(23)
    t=Table([['','Выполнил:\nСтудент Качуков Кирилл Дмитриевич\nГруппа ИПБП42'],['','Проверил:\nДольников Максим Геннадьевич']],colWidths=[76*mm,94*mm]); t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Report'),('FONTSIZE',(0,0),(-1,-1),12),('LEADING',(0,0),(-1,-1),15),('BOTTOMPADDING',(0,0),(-1,-1),13)])); story.append(t); gap(19)
    p('Ростов-на-Дону\n2026 г.','center')
    if draft: p('Предварительная версия: эксперимент на CIFAR-100 не выполнен.','center')
    page(); h('1. Цель работы')
    p('Изучить и сравнить методы машинного обучения с учителем при классификации цветных изображений CIFAR-100: одиночные классификаторы, ансамбли и свёрточные нейронные сети. Рассмотреть четыре способа постановки задачи и оценить точность на независимой тестовой выборке.')
    h('2. Задачи')
    p('Выполнить предобработку изображений, сформировать целевые метки варианта 2, подобрать гиперпараметры шести традиционных алгоритмов, реализовать три CNN, построить матрицы ошибок и кривые обучения, сравнить Accuracy и объяснить результаты.')
    table([['Задача','Целевые метки'],['Бинарная','fish = 1, прочие классы = 0'],['Категориальная','ray = 0, shark = 1, trout = 2'],['One-hot','ray = [1,0,0]; shark = [0,1,0]; trout = [0,0,1]'],['Multilabel','clock, plain, spider; соответствующие суперклассы и точные классы']],[46,124])
    h('3. Структура проекта')
    table([['Модуль','Назначение'],['main.py; config.py','Запуск эксперимента, настройки варианта'],['src/data/','Загрузка CIFAR-100, метки и признаки'],['src/models/','Одиночные методы, ансамбли, CNN'],['src/training/','Перебор параметров, обучение и выбор эпохи'],['src/evaluation/','Метрики, матрицы ошибок, графики и отчёт'],['src/utils/; tests/','Seed, устройство, автономная проверка'],['data/; results/','Датасет (не в Git), результаты эксперимента']],[62,108])
    p('Структура соответствует общей организации предоставленного примера варианта 12. Реализация и параметры адаптированы к варианту 2.')
    page(); h('4. Ход выполнения работы'); sub('4.1. Данные и формирование выборок')
    p('CIFAR-100 включает 50 000 обучающих и 10 000 тестовых изображений RGB размером 32 × 32, 100 точных классов и 20 суперклассов. Используются исходные fine_labels и coarse_labels из официального архива. В бинарной задаче положительными считаются aquarium_fish, flatfish, ray, shark и trout.')
    p('Из официальной обучающей части выделяется 20 % на Validation со стратификацией и seed = 42. Для бинарной задачи в Train оставляются все 2 000 положительных объектов и случайные 2 000 отрицательных. Validation и Test сохраняют исходный дисбаланс 5 % / 95 %. Тестовые метки используются только для формирования заданных подмножеств и вычисления метрик, но не передаются модели для предсказания.')
    table([['Задача','Train','Validation','Test'],['Бинарная','4 000','10 000','10 000'],['Категориальная','1 200','300','300'],['One-hot','1 200','300','300'],['Multilabel','1 200','300','300']],[76,31,31,32])
    p('В многоклассовых задачах используются одни и те же изображения и разбиение. В multilabel выход содержит шесть независимых индикаторов, сначала три суперкласса, затем три точных класса.')
    table([['Класс','Суперкласс','Вектор меток'],['clock','household_electrical_devices','[1,0,0,1,0,0]'],['plain','large_natural_outdoor_scenes','[0,1,0,0,1,0]'],['spider','non-insect_invertebrates','[0,0,1,0,0,1]']],[24,96,50])
    sub('4.2. Предварительная обработка')
    p('Для классических алгоритмов изображение преобразуется в 540 признаков: 192 средних RGB по блокам 4 × 4, 24 значения цветовых гистограмм и 324 компоненты HOG. HOG описывает распределение направлений градиента яркости. StandardScaler обучается только на Train. CNN получают исходную пространственную структуру 3 × 32 × 32; пиксели делятся на 255 и нормализуются по среднему и стандартному отклонению Train для каждого канала.')
    page(); h('4.3. Одиночные и ансамблевые методы')
    p('Для каждого метода перебирается конечная сетка ParameterGrid. Модели обучаются на Train, выбирается максимальная Accuracy на Validation. Test не участвует в подборе. При равенстве сохраняется первая конфигурация. В one-hot используется OneVsRestClassifier и argmax оценок, в multilabel — MultiOutputClassifier с независимым бинарным решением для каждой метки.')
    table([['Метод','Сетка гиперпараметров'],['KNN','k = 3, 7; weights = uniform, distance'],['SVM (RBF)','C = 1, 10; gamma = scale, 0.001'],['DecisionTree','max_depth = 8, 16, None; min_samples_leaf = 1, 5'],['RandomForest','n_estimators = 60, 120; max_depth = 12, None'],['Bagging','n_estimators = 30, 60; max_samples = 0.7, 1.0'],['GradientBoosting','max_iter = 60, 120; learning_rate = 0.05, 0.1; max_leaf_nodes = 15']],[48,122])
    for name in list(EXPLANATIONS)[:6]: p(name+': '+EXPLANATIONS[name])
    page(); h('4.4. Свёрточные нейронные сети')
    p('Свёрточный слой применяет обучаемые фильтры к локальным областям изображения. ReLU вводит нелинейность. Сравниваются три архитектуры PyTorch с различной глубиной, пространственным уменьшением и нормализацией. В каждой выходной слой формирует логиты.')
    table([['Архитектура','Структура'],['CNN_SingleConv','Conv(3→16, 3×3), ReLU, Flatten, Linear(16384→32), ReLU, Linear'],['CNN_MultiConv','3 Conv (16, 32, 64; stride 2), ReLU, Flatten, Linear(1024→64), ReLU, Linear'],['CNN_Pool_BN','3 блока Conv (16, 32, 64), BatchNorm, ReLU, MaxPool(2); Flatten, Linear(1024→64), ReLU, Dropout(0.3), Linear']],[50,120])
    p('Размер выхода: 1 для binary, 3 для двух многоклассовых задач и 6 для multilabel. Функции потерь: BCEWithLogitsLoss для binary/multilabel, CrossEntropyLoss для целых меток, −Σ yᵢ log softmax(z)ᵢ для one-hot. Для бинарных индикаторов порог вероятности 0,5; для трёх взаимоисключающих классов — argmax.')
    p('Оптимизатор AdamW: lr = 0,001, weight_decay = 0,0001; batch size по умолчанию 64, 20 эпох. Сохраняется состояние с максимальной Validation Accuracy. Графики отражают Loss и Accuracy по эпохам на Train/Validation. Train-метрики агрегируются во время обновления весов, Validation — после эпохи.')
    counts=[['Архитектура','1 выход','3 выхода','6 выходов']]
    for name in NAMES: counts.append([name,*[f'{parameter_count(build(name,k)):,}'.replace(',',' ') for k in (1,3,6)]])
    table(counts,[70,33,33,34]); p('Число обучаемых параметров вычисляется программно. Один свёрточный слой может содержать больше параметров всей сети из-за большого входа полносвязного слоя.')
    page(); h('5. Результаты и интерпретация')
    p('Accuracy = число полностью правильных предсказаний / число изображений. Для multilabel применяется subset accuracy: совпадение всех шести индикаторов. Дополнительно рассчитываются macro-F1, balanced accuracy (кроме multilabel) и доля правильных отдельных меток (Hamming Accuracy) для multilabel.')
    p('В бинарной задаче стратегия «всё other» даёт Accuracy 0,95 при balanced accuracy 0,5. Поэтому высокая обычная точность сама по себе не доказывает распознавание рыб. Для каждой матрицы ошибок строки — фактические классы, столбцы — предсказанные; диагональ — правильные ответы. Для multilabel строятся шесть отдельных матриц 2 × 2.')
    if not rows:
        sub('5.1. Статус эксперимента')
        p('Официальный архив CIFAR-100 не был доступен в среде подготовки проекта: сетевые запросы к источникам датасета завершились ошибкой DNS. Поэтому обучение на реальных изображениях, численные значения метрик и экспериментальные графики в этой предварительной версии отсутствуют.')
        p('Автономный smoke-тест на синтетических данных проверил четыре постановки задачи, 36 запусков моделей, расчёт метрик и построение матриц. Синтетическая точность не используется как результат CIFAR-100.')
        p('После команды python main.py формируются summary_metrics.csv, predictions/, learning/, search/, plots/ и данный отчёт с фактическими таблицами, матрицами и выводами. До этого момента определять лучшие и худшие методы нельзя.')
        sub('6. Предварительный вывод'); p('Разработана модульная реализация всех требуемых алгоритмов, кодирования меток и оценивания. Окончательный вывод о сравнительной точности требует запуска на CIFAR-100.')
    else:
        p(f"Параметры запуска: устройство {info['device']}, эпох CNN: {info['epochs']}; режим: {'быстрый, ограниченная сетка' if info['quick'] else 'обычный'}. Выполнено моделей: {len(rows)} из 36.")
        for task in TASKS:
            rr=[r for r in rows if r['task']==task]
            if not rr: continue
            page(); h('5. '+TITLES[task]); folder=output/'plots'/task
            size=info['sizes'][task]; p(f"Фактические размеры: Train {size['train']}, Validation {size['validation']}, Test {size['test']}.")
            best=max(float(r['accuracy']) for r in rr); worst=min(float(r['accuracy']) for r in rr)
            b=[r for r in rr if float(r['accuracy'])==best]; w=[r for r in rr if float(r['accuracy'])==worst]
            data=[['Модель','Val Acc','Test Acc','Macro-F1','Bal Acc / Ham Acc','Парам.']]; highlights=[]
            for i,r in enumerate(rr,1):
                alt=r['hamming_accuracy'] if task=='multilabel' else r['balanced_accuracy']; a=float(r['accuracy'])
                data.append([r['model'],f"{float(r['val_accuracy']):.4f}",f'{a:.4f}',f"{float(r['macro_f1']):.4f}",f'{float(alt):.4f}',r['parameters'] or '—'])
                if a==best: highlights.append((i,'#e1efd9'))
                elif a==worst: highlights.append((i,'#f9e3d8'))
            table(data,[48,21,21,22,32,26],highlights)
            p(f"Максимальная Accuracy: {', '.join(r['model'] for r in b)} ({best:.4f}); минимальная: {', '.join(r['model'] for r in w)} ({worst:.4f}). Разрыв: {(best-worst)*100:.2f} п.п.")
            if task=='binary': p(f'Сравнение с константным прогнозом other (0,95): лучший результат отличается на {(best-.95)*100:+.2f} п.п. Следует отдельно оценивать balanced accuracy и ошибки fish.')
            p('Возможное объяснение результата лидера: '+EXPLANATIONS[b[0]['model']]); p('Возможное ограничение аутсайдера: '+EXPLANATIONS[w[0]['model']]); image(folder/'accuracy_comparison.png','Сравнение точности на Test.',maxh=70)
            page(); sub('Выбранные гиперпараметры и примеры изображений')
            table([['Модель','Параметры, выбранные по Validation / настройки CNN']]+[[r['model'],', '.join(f'{k}={v}' for k,v in json.loads(r['hyperparameters']).items())] for r in rr],[49,121]); image(folder/'examples.png','Примеры изображений из Train.',maxh=74)
            page(); sub('Кривые обучения и число параметров CNN'); image(folder/'cnn_learning_curves.png','Loss и Accuracy по эпохам.',maxh=95); image(folder/'cnn_parameters_comparison.png','Число обучаемых параметров.',maxh=73)
            p('Снижение Train Loss при росте Validation Loss может свидетельствовать о переобучении. Сохранение лучшей эпохи по Validation Accuracy снижает влияние последующих ухудшений.')
            for i in range(0,len(rr),3 if task!='multilabel' else 2):
                page(); sub('Матрицы ошибок — '+TITLES[task])
                for r in rr[i:i+(3 if task!='multilabel' else 2)]:
                    image(folder/'confusion_matrices'/f"{r['model']}.png",r['model'],maxh=68 if task!='multilabel' else 97)
        page(); h('6. Вывод')
        for task in TASKS:
            rr=[r for r in rows if r['task']==task]
            if rr:
                top=max(float(r['accuracy']) for r in rr); low=min(float(r['accuracy']) for r in rr)
                p(f"{TITLES[task]}: лучшие — {', '.join(r['model'] for r in rr if float(r['accuracy'])==top)} ({top:.4f}); худшие — {', '.join(r['model'] for r in rr if float(r['accuracy'])==low)} ({low:.4f}).")
        p('Сравнение выполнено на фиксированных тестовых выборках. Сопоставлять Accuracy разных постановок напрямую некорректно: различаются число классов, дисбаланс и критерий полного совпадения. Выводы относятся к использованным признакам, сеткам гиперпараметров, архитектурам и одному разбиению. Для устойчивого сравнения полезны повторные запуски с разными seed.')
    sub('Источники'); p('1. Методические указания «Лаб 4 Классификация» (предоставленный PDF). 2. CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar.html. 3. Пример структуры: https://github.com/Absult56/Ml_lab4. 4. Документация scikit-learn и PyTorch.')
    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont('Report',9); canvas.setFillColor(colors.HexColor('#555555'))
        if doc.page>1: canvas.drawRightString(190*mm,285*mm,'Лабораторная работа № 4 | Вариант 2')
        canvas.drawCentredString(105*mm,12*mm,str(doc.page)); canvas.restoreState()
    SimpleDocTemplate(str(pdf_path),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=20*mm,bottomMargin=20*mm,title='Лабораторная работа № 4 — Вариант 2',author='Качуков Кирилл Дмитриевич').build(story,onFirstPage=footer,onLaterPages=footer)
    if not draft: (output/'report.md').write_text('\n'.join(md),encoding='utf-8')
    print(f'PDF: {pdf_path}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,default=RESULTS_DIR); parser.add_argument('--draft',action='store_true'); parser.add_argument('--pdf',type=Path); args=parser.parse_args(); generate(args.output,args.draft,args.pdf)
