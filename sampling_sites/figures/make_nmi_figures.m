function make_nmi_figures(whichSet, outDir)
%MAKE_NMI_FIGURES  Revised figure labels, original 7 December 2026 measurements.
%   make_nmi_figures                   % 5 main + 6 supplementary figures
%   make_nmi_figures('main')           % main text only
%   make_nmi_figures('supp')           % supplementary figures only
%   make_nmi_figures('audiomnist')     % one figure by its TeX basename
%   make_nmi_figures('all', fullfile(tempdir,'sampling-figures'))
%
%   No data files, original PDF files or optional toolboxes are required.
%   All numerical inputs are in archivedData at the end of this file.
%   Target: desktop MATLAB R2025b. Existing figures and global defaults
%   are left untouched. No retraining or statistical resampling occurs.
%
%   Standard outputs below outDir:
%     figures/     vector PDF, same basenames used by the two TeX files
%     editable/    MATLAB FIG, including editable axes and vector marks
%     previews/    600 dpi PNG for checking at high magnification
%   An all-figure run also builds sampling_figures.zip with PDFs only.
%   Use openfig('path/to/name.fig','new','visible') to edit a saved figure.
%
%   Manuscript: Training changes where spike sampling disrupts decisions
%   The separate CSV copies in this directory are for inspection only.

if nargin < 1 || isempty(whichSet)
    whichSet = 'all';
end
if nargin < 2 || isempty(outDir)
    outDir = fullfile(tempdir,'sampling-figures');
end
outDir = char(outDir);
whichSet = lower(strtrim(char(whichSet)));
names = {'historical','intervention','decision','fixed','audiomnist', ...
         'ranking','prospective','transfer','reversal','confirmation','voting'};
draw = {@historicalPlot,@interventionPlot,@decisionPlot,@fixedPlot, ...
        @audioPlot,@rankingPlot,@prospectivePlot,@transferPlot, ...
        @reversalPlot,@confirmationPlot,@votingPlot};
heights = [69 124 70 69 82 72 70 83 74 72 76];  % millimetres
switch whichSet
    case 'all'
        ids = 1:numel(names);
    case 'main'
        ids = 1:5;
    case 'supp'
        ids = 6:numel(names);
    otherwise
        ids = find(strcmpi(whichSet,names));
        if isempty(ids)
            error('NMI:Selection','Use all, main, supp, or one of: %s.', ...
                strjoin(names,', '));
        end
end
C = journalStyle();
D = archivedData();
checkInputs(D);
for folder = {'figures','editable','previews'}
    pathName = fullfile(outDir,folder{1});
    if ~isfolder(pathName)
        [ok,msg] = mkdir(pathName);
        if ~ok
            error('NMI:Folder','Cannot create %s. %s',pathName,msg);
        end
    end
end
pdfList = cell(1,numel(ids));
for j = 1:numel(ids)
    k = ids(j);
    nm = names{k};
    fprintf('[%02d/%02d] %s\n',j,numel(ids),nm);
    g = newPage(nm,heights(k),C);
    closePage = onCleanup(@() closeOwnFigure(g.fig));
    render = draw{k};
    render(g,D);
    drawnow;
    checkPage(g,nm);
    pdfList{j} = fullfile('figures',[nm '.pdf']);
    pdfPath = fullfile(outDir,pdfList{j});
    figPath = fullfile(outDir,'editable',[nm '.fig']);
    pngPath = fullfile(outDir,'previews',[nm '.png']);
    print(g.fig,pdfPath,'-dpdf','-vector');
    savefig(g.fig,figPath);
    print(g.fig,pngPath,'-dpng',sprintf('-r%d',C.dpi));
    for output = {pdfPath,figPath,pngPath}
        info = dir(output{1});
        assert(~isempty(info) && info.bytes > 0,'Missing output: %s',output{1});
    end
    clear closePage
end
if strcmp(whichSet,'all')
    zip(fullfile(outDir,'sampling_figures.zip'),pdfList,outDir);
end
fprintf('Done. Output folder: %s\n',outDir);
end

function C = journalStyle()
% Adjust colours and type here. Opaque RGB marks survive vector export.
C.font = 'Arial';
fontNames = listfonts;
if ~any(strcmpi(fontNames,C.font))
    C.font = 'Helvetica';
end
C.width = 178;                          % final figure width, mm
C.dpi = 600;
C.tick = 6.35;
C.label = 6.9;
C.key = 6.35;
C.heading = 7;
C.letter = 8.5;
C.ink    = [23 43 60]/255;
C.blue   = [0 104 157]/255;
C.orange = [183 73 11]/255;
C.purple = [107 79 151]/255;
C.slate  = [81 103 121]/255;
C.light  = [163 181 194]/255;
C.grid   = [220 229 235]/255;
C.zero   = [104 123 137]/255;
C.band   = [235 244 248]/255;
C.pale   = [203 214 223]/255;
C.white  = [1 1 1];
end

function g = newPage(nm,h,C)
% Use physical coordinates for reproducible spacing, independent of the
% screen resolution. Layout coordinates are mm measured from the top left.
w = C.width;
f = figure('Visible','off','WindowStyle','normal','Color',C.white, ...
    'MenuBar','none','ToolBar','none','Name',nm,'NumberTitle','off', ...
    'Units','centimeters','Position',[1 1 w/10 h/10], ...
    'InvertHardcopy','off','Resize','off');
set(f,'PaperUnits','centimeters','PaperSize',[w h]/10, ...
    'PaperPositionMode','manual','PaperPosition',[0 0 w h]/10);
paper = axes('Parent',f,'Units','normalized','Position',[0 0 1 1], ...
    'XLim',[0 w],'YLim',[0 h],'YDir','reverse','Visible','off', ...
    'Color','none','NextPlot','add','Tag','Layout_mm');
g = struct('fig',f,'paper',paper,'w',w,'h',h,'C',C);
end

function closeOwnFigure(f)
if isgraphics(f)
    delete(f);
end
end

function checkInputs(D)
% Check paired contrasts, interval direction, counts and data completeness.
assert(isequal(size(D.historical),[6 5]) && size(D.intervention,1)==20);
assert(size(D.reversal,1)==40);
assert(size(D.prospective,1)==15 && all(ismember(D.prospective(:,5),[1 2])));
assert(size(D.audio,1)==14 && size(D.transferCI,1)==6);
assert(all(sum(D.votes(:,2:4),2)==D.votes(:,5)) && all(D.votes(:,5)==2264));
assert(all(D.energy(:,2)>0) && size(D.energy,1)==4);
assert(all(D.confirm(:,5)==20) && all(D.reversal(:,6)>=0));
for t = 1:3
    raw = D.fixed(D.fixed(:,1)==t,3:4);
    mu = D.fixedCI(D.fixedCI(:,1)==t,3);
    assert(size(raw,1)==10 && max(abs(mean(raw,1)-mu.'))<1e-9, ...
        'Paired seed means disagree with the archived summary.');
end
triples = [D.decision(:,2:4); D.decision(:,5:7); D.decision(:,8:10); ...
    D.decision(:,11:13); D.fixedCI(:,3:5); D.audio(:,3:5); ...
    D.confirmCI(:,2:4); D.rank(:,5:7); D.transferCI(:,3:5)];
assert(all(triples(:,2)<=triples(:,1) & triples(:,1)<=triples(:,3)));
end

function checkPage(g,nm)
% Warn about actual font extents on the user's system, without resizing
% scientific content. This check applies to layout text, not data marks.
h = findall(g.paper,'Type','text');
for k = 1:numel(h)
    if isempty(get(h(k),'String')) || strcmp(get(h(k),'Visible'),'off')
        continue
    end
    b = get(h(k),'Extent');
    if b(1)<-0.2 || b(2)<-0.2 || b(1)+b(3)>g.w+0.2 || b(2)+b(4)>g.h+0.2
        warning('NMI:LabelBounds','%s: check the label "%s" in the preview.', ...
            nm,get(h(k),'String'));
    end
end
end

%% Reusable vector graphics
function a = panel(g,b,xl,yl,xt,yt)
% b = [left top width height], all in millimetres.
C = g.C;
pos = [b(1)/g.w,1-(b(2)+b(4))/g.h,b(3)/g.w,b(4)/g.h];
a = axes('Parent',g.fig,'Units','normalized','Position',pos, ...
    'PositionConstraint','innerposition','NextPlot','add','Box','off', ...
    'Color','none','FontName',C.font,'FontUnits','points','FontSize',C.tick, ...
    'FontWeight','normal','TickDir','out','TickLength',[0.012 0.012], ...
    'XLim',xl,'YLim',yl,'XTick',xt,'YTick',yt,'XColor',C.ink, ...
    'YColor',C.ink,'LineWidth',0.55,'TickLabelInterpreter','none', ...
    'XGrid','off','YGrid','off','XMinorTick','off','YMinorTick','off', ...
    'XTickLabelRotation',0,'YTickLabelRotation',0,'Layer','bottom');
if isempty(yt)
    set(a,'YColor','none');
end
if isempty(xt)
    set(a,'XColor','none');
end
end

function a = rowsPanel(g,b,xl,xt,yl,labels,yy)
% Downward ordered rows. Keep text outside the plotting rectangle.
a = panel(g,b,xl,yl,xt,[]);
set(a,'YDir','reverse');
for r = 1:numel(labels)
    y = b(2) + b(4)*(yy(r)-yl(1))/diff(yl);
    writeAt(g,b(1)-2.7,y,labels{r},'right',g.C.tick,'normal',0);
end
end

function writeAt(g,x,y,str,align,sz,weight,ang)
text(g.paper,x,y,str,'FontName',g.C.font,'FontUnits','points', ...
    'FontSize',sz,'FontWeight',weight,'Color',g.C.ink,'Interpreter','none', ...
    'HorizontalAlignment',align,'VerticalAlignment','middle', ...
    'Rotation',ang,'Clipping','off','Visible','on');
end

function heading(g,x,y,letter,str)
writeAt(g,x,y,letter,'left',g.C.letter,'bold',0);
if ~isempty(str)
    writeAt(g,x+5.2,y+0.12,str,'left',g.C.heading,'bold',0);
end
end

function xLabel(g,b,str)
writeAt(g,b(1)+b(3)/2,b(2)+b(4)+9.1,str,'center',g.C.label,'normal',0);
end

function yLabel(g,x,b,str)
writeAt(g,x,b(2)+b(4)/2,str,'center',g.C.label,'normal',90);
end

function stroke(a,x,y,c,w,ls)
if nargin<6
    ls = '-';
end
line('Parent',a,'XData',x,'YData',y,'Color',c,'LineWidth',w, ...
    'LineStyle',ls,'Marker','none','Clipping','on');
end

function marks(a,x,y,c,m,sz,filled)
if filled
    edge = [1 1 1];
    face = c;
    lw = 0.45;
else
    edge = c;
    face = [1 1 1];
    lw = 0.95;
end
line('Parent',a,'XData',x,'YData',y,'Color',c,'LineStyle','none', ...
    'Marker',m,'MarkerSize',sz,'MarkerFaceColor',face, ...
    'MarkerEdgeColor',edge,'LineWidth',lw,'Clipping','on');
end

function block(a,xl,yl,c)
patch('Parent',a,'XData',xl([1 2 2 1]),'YData',yl([1 1 2 2]), ...
    'FaceColor',c,'EdgeColor','none','Clipping','on');
end

function gridLines(a,orient,ticks,C,emphasizeZero)
xl = get(a,'XLim');
yl = get(a,'YLim');
for v = ticks(:).'
    if v==0 && emphasizeZero
        colour = C.zero;
        width = 0.76;
        style = '--';
    else
        colour = C.grid;
        width = 0.5;
        style = '-';
    end
    if strcmp(orient,'x')
        if v>xl(1) && v<xl(2)
            stroke(a,[v v],yl,colour,width,style);
        end
    elseif v>yl(1) && v<yl(2)
        stroke(a,xl,[v v],colour,width,style);
    end
end
end

function hInterval(a,y,triple,c,m,sz,halfCap)
% triple = [estimate lower upper]. Do not infer bounds from the mean.
if nargin<7
    halfCap = 0.066;
end
lo = triple(2);
hi = triple(3);
if hi>lo
    stroke(a,[lo hi],[y y],c,1.05);
    stroke(a,[lo lo NaN hi hi],y+[-halfCap halfCap NaN -halfCap halfCap],c,0.75);
end
marks(a,triple(1),y,c,m,sz,true);
end

function vInterval(a,x,lo,hi,c,halfCap,width)
stroke(a,[x x],[lo hi],c,width);
if halfCap>0
    stroke(a,x+[-halfCap halfCap NaN -halfCap halfCap], ...
        [lo lo NaN hi hi],c,0.8*width);
end
end

function key(g,x,y,label,c,m,style,filled)
% Each key is in page coordinates, outside the data and immune to overlap
% caused by automatic legend placement. Marker and text stay editable.
if ~isempty(style)
    stroke(g.paper,[x x+6],[y y],c,1.12,style);
end
if ~isempty(m)
    marks(g.paper,x+3,y,c,m,4.65,filled);
end
writeAt(g,x+7.5,y,label,'left',g.C.key,'normal',0);
end

function labelData(g,a,x,y,str,align,sz,colour,weight)
text(a,x,y,str,'Interpreter','none','FontName',g.C.font, ...
    'FontSize',sz,'FontUnits','points','FontWeight',weight, ...
    'HorizontalAlignment',align,'VerticalAlignment','middle', ...
    'Color',colour,'Clipping','off');
end

function seedLines(a,x,values,C)
for r = 1:size(values,1)
    stroke(a,x,values(r,:),C.light,0.60);
end
for r = 1:size(values,1)
    marks(a,x,values(r,:),C.light,'o',2.75,true);
end
end

%% Main text
function historicalPlot(g,D)
C = g.C;
titles = {'SHD','SSC'};
letters = 'ab';
colours = [C.blue;C.orange;C.purple];
symbols = {'o','s','^'};
lines = {'-','--',':'};
for k = 1:2
    b = [17+86*(k-1) 10 68 42];
    heading(g,b(1)-7,4.6,letters(k),titles{k});
    a = panel(g,b,[0.70 3.30],[-43 3],1:3,-40:10:0);
    set(a,'XTickLabel',{'Kernel','Mixer','Both'});
    gridLines(a,'y',-40:10:0,C,true);
    data = D.historical(D.historical(:,1)==k,:);
    for s = 1:3
        % A small horizontal dodge separates nearly coincident seed values.
        xx = (1:3)+(s-2)*0.055;
        stroke(a,xx,data(s,3:5),colours(s,:),1.13,lines{s});
        marks(a,xx,data(s,3:5),colours(s,:),symbols{s},5.0,true);
    end
    if k==1
        yLabel(g,3.8,b,'Sampled minus deterministic accuracy (pp)');
    end
end
writeAt(g,48,63.2,'Training seed','left',C.key,'bold',0);
for s = 1:3
    key(g,68+20*(s-1),63.2,num2str(data(s,2)),colours(s,:),symbols{s},lines{s},true);
end
end

function interventionPlot(g,D)
C = g.C;
titles = {'Libras hand movements','Articulated words'};
letters = 'abcd';
bounds = [-9 20.5; -11 5; 28 60; 72 94];
ticks = {-5:5:20,-10:2:4,30:5:60,75:5:90};
for row = 1:2
    for k = 1:2
        j = 2*(row-1)+k;
        b = [17+87*(k-1) 10+53*(row-1) 68 39];
        if row==1
            heading(g,b(1)-7,4.7,letters(j),titles{k});
        else
            heading(g,b(1)-7,58.1,letters(j),'');
        end
        a = panel(g,b,[0.77 3.23],bounds(j,:),1:3,ticks{j});
        set(a,'XTickLabel',{'Early','None','Late'});
        gridLines(a,'y',ticks{j},C,row==1);
        cols = (3:5)+3*(row-1);
        u = D.intervention(D.intervention(:,1)==k,cols);
        seedLines(a,1:3,u,C);
        mu = mean(u,1);
        stroke(a,1:3,mu,C.ink,1.60);
        marks(a,1:3,mu,C.ink,'o',5.1,true);
        if k==1 && row==1
            yLabel(g,3.8,b,'Extra loss at the late site (pp)');
        elseif k==1
            yLabel(g,3.8,b,'Deterministic accuracy (%)');
        end
    end
end
writeAt(g,94,112,'Site of the strong penalty during training','center',C.label,'normal',0);
key(g,48,119,'Paired initialization',C.light,'o','-',true);
key(g,94,119,'Mean over ten seeds',C.ink,'o','-',true);
end

function decisionPlot(g,D)
C = g.C;
labels = {'EMG gestures','Body activity','Cochlear digits'};
titles = {'Unit late penalty vs conventional training','Unit late penalty vs active controls'};
letters = 'ab';
legend1 = {'Selected','vs unit early'};
legend2 = {'Deterministic','vs unit split'};
for k = 1:2
    b = [25+89*(k-1) 11 59 37];
    heading(g,3+89*(k-1),4.7,letters(k),titles{k});
    a = rowsPanel(g,b,[-2.45 4.75],-2:4,[0.5 3.5],labels,1:3);
    gridLines(a,'x',-2:4,C,true);
    for r = 1:3
        ci = D.decision(r,(2:7)+6*(k-1));
        hInterval(a,r-0.15,ci(1:3),C.blue,'o',4.95,0.064);
        hInterval(a,r+0.15,ci(4:6),C.orange,'s',4.65,0.064);
    end
    xLabel(g,b,'Paired accuracy difference (pp)');
    key(g,14+89*(k-1),64.4,legend1{k},C.blue,'o','-',true);
    key(g,47+89*(k-1),64.4,legend2{k},C.orange,'s','-',true);
end
end

function fixedPlot(g,D)
C = g.C;
titles = {'EMG gestures','Body activity','Cochlear digits'};
letters = 'abc';
colours = [C.orange;C.blue];
for k = 1:3
    b = [16+54.4*(k-1) 10.2 48.4 42.4];
    heading(g,b(1)-5.5,4.7,letters(k),titles{k});
    a = panel(g,b,[0.54 2.46],[-5.25 8.5],1:2,-4:2:8);
    set(a,'XTickLabel',{'Kernel','Mixer'});
    if k>1
        set(a,'YTickLabel',repmat({''},1,numel(get(a,'YTick'))));
    end
    gridLines(a,'y',-4:2:8,C,true);
    u = D.fixed(D.fixed(:,1)==k,3:4);
    seedLines(a,1:2,u,C);
    ci = D.fixedCI(D.fixedCI(:,1)==k,3:5);
    stroke(a,[1 2],ci(:,1).',C.ink,1.55);
    for j = 1:2
        c = colours(j,:);
        vInterval(a,j,ci(j,2),ci(j,3),c,0.065,1.35);
        marks(a,j,ci(j,1),c,'o',5.7,true);
        x = [0.875 2.125];
        align = {'right','left'};
        labelData(g,a,x(j),ci(j,1),sprintf('%+.2f',ci(j,1)), ...
            align{j},C.tick,C.ink,'bold');
    end
    if k==1
        yLabel(g,3.8,b,'Training effect (pp)');
    end
end
writeAt(g,94,63.3,'Sampling site in both blocks','center',C.label,'normal',0);
end

function audioPlot(g,D)
C = g.C;
titles = {'P-SpikeSSM','CRISP'};
letters = 'ab';
labels = {{'K1 + K2','M1 + M2','K1 + M1','K1 + M2','M1 + K2','K2 + M2','Selected'}, ...
          {'L1 + L2','L3 + L4','L1 + L3','L1 + L4','L2 + L3','L2 + L4','Selected'}};
bounds = [-2.75 1.75;-1.35 10.95];
ticks = {-2:1,0:2:10};
yy = [1:6 7.35];
yl = [0.36 7.99];
palette = [C.orange;C.blue;repmat(C.slate,4,1);C.ink];
for k = 1:2
    dx = 89*(k-1);
    b = [19.5+dx 11 52.4 55.5];
    heading(g,3+dx,4.7,letters(k),titles{k});
    writeAt(g,84+dx,5.0,'Mean (pp)','right',C.tick,'bold',0);
    a = rowsPanel(g,b,bounds(k,:),ticks{k},yl,labels{k},yy);
    block(a,bounds(k,:),[0.52 2.48],C.band);
    gridLines(a,'x',ticks{k},C,true);
    stroke(a,bounds(k,:),[6.67 6.67],C.light,0.65);
    ci = D.audio(D.audio(:,1)==k,3:5);
    for r = 1:7
        m = 'o';
        sz = 4.25;
        wt = 'normal';
        if r==7
            m = 'd';
        end
        if r<=2 || r==7
            sz = 5.15;
            wt = 'bold';
        end
        hInterval(a,yy(r),ci(r,:),palette(r,:),m,sz,0.102);
        y = b(2)+b(4)*(yy(r)-yl(1))/diff(yl);
        writeAt(g,84+dx,y,sprintf('%+.2f',ci(r,1)),'right',C.tick,wt,0);
    end
end
writeAt(g,89,76.5,'Change in single-pass accuracy (percentage points)', ...
    'center',C.label,'normal',0);
end

%% Supplementary Figs. 4 and 5
function reversalPlot(g,D)
C = g.C;
titles = {'Sports activities','Speaker identity'};
letters = 'ab';
xBounds = [-0.44 0.56;-0.50 0.94];
yBounds = [-1.32 1.05;-0.45 2.20];
xTicks = {-0.4:0.2:0.4,[-0.4 0 0.4 0.8]};
yTicks = {-1:0.5:1,0:0.5:2};
colours = [C.blue;C.orange];
symbols = {'o','^'};
for k = 1:2
    b = [15+56*(k-1) 11 43 40.5];
    heading(g,b(1)-10,4.8,letters(k),titles{k});
    a = panel(g,b,xBounds(k,:),yBounds(k,:),xTicks{k},yTicks{k});
    gridLines(a,'x',0,C,true);
    gridLines(a,'y',0,C,true);
    if k==1
        yLabel(g,3.0,b,'Observed gap (pp)');
    end
    xLabel(g,b,'Predicted gap (pp)');
    u = D.reversal(D.reversal(:,1)==k,:);
    for r = 1:size(u,1)
        hw = 1.96*u(r,6);
        vInterval(a,u(r,4),u(r,5)-hw,u(r,5)+hw,C.light,0,0.8);
    end
    for j = 1:2
        q = u(u(:,2)==32*j,:);
        marks(a,q(:,4).',q(:,5).',colours(k,:),symbols{j},4.25,true);
    end
end
b = [132 11 41.5 40.5];
heading(g,119,4.8,'c','Near the boundary');
a = rowsPanel(g,b,[-4.4 8.1],-4:2:8,[0.48 2.52],{'Correct','Wrong'},1:2);
gridLines(a,'x',0,C,true);
for k = 1:2
    q = D.boundary(D.boundary(:,1)==k,:);
    marks(a,q(:,3).',q(:,2).'+(k-1.5)*0.23,colours(k,:), ...
        symbols{k},5.25,true);
end
xLabel(g,b,'Observed gap (pp)');
key(g,10,68,'a, b   Width 32',C.ink,'o','',true);
key(g,47,68,'a, b   Width 64',C.ink,'^','',true);
key(g,89,68,'c   Sports activities',C.blue,'o','',true);
key(g,132,68,'c   Speaker identity',C.orange,'^','',true);
end

function confirmationPlot(g,D)
C = g.C;
heading(g,3,4.8,'a','Site-selection accuracy');
heading(g,95,4.8,'b','Induced errors minus margin rule');
labels = {'Pen, width 32','Pen, width 64','Arabic, width 32','Arabic, width 64'};
b = [28 11 57 39];
% Every method selected the costly site on at least 19 of 20 seeds.
% Show the full count next to each mark and retain a labelled percent axis.
a = rowsPanel(g,b,[89 102],90:2:100,[0.5 4.5],labels,1:4);
gridLines(a,'x',90:2:100,C,false);
stroke(a,get(a,'XLim'),[2.5 2.5],C.light,0.55);
for r = 1:4
    n = D.confirm(r,5);
    for k = 1:2
        h = D.confirm(r,2+k);
        x = 100*h/n;
        y = r+(k-1.5)*0.36;
        if k==1
            marks(a,x,y,C.blue,'o',4.85,true);
        else
            marks(a,x,y,C.orange,'s',4.5,true);
        end
        labelData(g,a,x-0.58,y,sprintf('%d/%d',h,n),'right',C.tick,C.ink,'normal');
    end
end
xLabel(g,b,'Correct site selections (%)');
b = [113 11 59.5 39];
a = rowsPanel(g,b,[-8.3 0.95],-8:2:0,[0.5 3.5],{'Pooled','Pen','Arabic'},1:3);
gridLines(a,'x',-8:2:0,C,true);
for r = 1:3
    hInterval(a,r,D.confirmCI(r,2:4),C.blue,'o',5.0,0.067);
end
xLabel(g,b,'Paired hit-rate difference (pp)');
key(g,38,66.5,'Induced errors only',C.blue,'o','',true);
key(g,92,66.5,'Absolute margin change',C.orange,'s','',true);
end

%% Supplementary Figs. 1, 2, 3 and 6
function rankingPlot(g,D)
C = g.C;
heading(g,3,4.8,'a','Correct choices out of five');
heading(g,111,4.8,'b','Loss at the selected safer site');
rules = {'Perturbed margin','Earlier site','Local variance', ...
         'Output logit MSE','Unperturbed margin'};
families = {'CRISP','P-SpikeSSM','Reset LIF'};
b = [31 12 72 43];
a = rowsPanel(g,b,[0.5 3.5],[],[0.5 5.5],rules,1:5);
% One independent vector rectangle per cell. No raster heat map.
for j = 1:3
    for r = 1:5
        v = D.rank(r,j+1);
        t = max(0,min(1,(v-2.5)/2.5));
        colour = (1-t)*C.band+t*[0.018 0.286 0.455];
        if v==4
            colour = [0.075 0.395 0.57];
        end
        block(a,j+[-0.488 0.488],r+[-0.47 0.47],colour);
        fg = C.ink;
        if v>=4
            fg = C.white;
        end
        labelData(g,a,j,r,sprintf('%g',v),'center',6.85,fg,'bold');
    end
    writeAt(g,b(1)+(j-0.5)*b(3)/3,59.9,families{j},'center',C.tick,'normal',0);
end
b = [112 12 60 43];
a = rowsPanel(g,b,[0 5],0:5,[0.5 5.5],{},[]);
gridLines(a,'x',0:5,C,false);
for r = 1:5
    if mod(r,2)==0
        stroke(a,[0 5],[r r],C.grid,0.55,':');
    end
    hInterval(a,r,D.rank(r,5:7),C.blue,'o',4.95,0.10);
end
xLabel(g,b,'Mean test accuracy loss (pp)');
end

function prospectivePlot(g,D)
C = g.C;
titles = {'CRISP','P-SpikeSSM','Reset LIF'};
letters = 'abc';
limits = [13.5 5.1 12];
yt = {0:2:12,0:1:5,0:2:12};
for k = 1:3
    b = [15.5+54.5*(k-1) 10.5 48 42];
    heading(g,b(1)-5.7,4.7,letters(k),titles{k});
    a = panel(g,b,[0.78 2.22],[0 limits(k)],1:2,yt{k});
    if k==2
        set(a,'XTickLabel',{'Kernel','Mixer'});
    else
        set(a,'XTickLabel',{'Layer 1','Layer 2'});
    end
    if k==1
        yLabel(g,3.7,b,'Single-site accuracy loss (pp)');
    end
    gridLines(a,'y',yt{k},C,false);
    u = D.prospective(D.prospective(:,1)==k,:);
    % Identical horizontal offsets at each endpoint preserve the pairing.
    % This is important for the nearly coincident second-layer LIF losses.
    dx = (-2:2)*0.053;
    for r = 1:5
        stroke(a,[1 2]+dx(r),u(r,3:4),C.light,0.78);
    end
    for r = 1:5
        high = u(r,5);
        low = 3-high;
        marks(a,low+dx(r),u(r,low+2),C.blue,'o',4.3,false);
        marks(a,high+dx(r),u(r,high+2),C.blue,'o',4.85,true);
    end
end
key(g,36,64.5,'Predicted higher loss',C.blue,'o','',true);
key(g,92,64.5,'Predicted lower loss',C.blue,'o','',false);
end

function transferPlot(g,D)
C = g.C;
heading(g,3,4.8,'a','Two candidate sites');
heading(g,95,4.8,'b','Margin minus earlier-site rule');
labels = {'HAR, CRISP','HAR, reset LIF','HAR, P-SpikeSSM', ...
          'DVS, CRISP','DVS, reset LIF','DVS, P-SpikeSSM'};
b = [32 11 53.5 50.5];
a = rowsPanel(g,b,[-4 105],0:20:100,[0.5 6.5],labels,1:6);
gridLines(a,'x',0:20:100,C,false);
stroke(a,get(a,'XLim'),[3.5 3.5],C.light,0.65);
for r = 1:6
    marks(a,D.transfer(r,3),r-0.165,C.blue,'o',4.9,true);
    marks(a,D.transfer(r,4),r+0.165,C.orange,'s',4.55,true);
end
xLabel(g,b,'Correct top-site predictions (%)');
labels = {'Pooled (2 sites)','HAR (2 sites)','DVS (2 sites)', ...
          'Pooled (4 sites)','HAR (4 sites)','DVS (4 sites)'};
b = [118 11 55 50.5];
a = rowsPanel(g,b,[-78 58],-75:25:50,[0.5 6.5],labels,1:6);
gridLines(a,'x',-75:25:50,C,true);
stroke(a,get(a,'XLim'),[3.5 3.5],C.light,0.65);
for r = 1:6
    hInterval(a,r,D.transferCI(r,3:5),C.blue,'o',4.95,0.10);
end
xLabel(g,b,'Paired hit-rate difference (pp)');
key(g,44,77.5,'Margin perturbation',C.blue,'o','',true);
key(g,98,77.5,'Earlier site',C.orange,'s','',true);
end

function votingPlot(g,D)
C = g.C;
heading(g,3,4.8,'a','Certified decisions on SHD');
heading(g,98,4.8,'b','Measured module energy');
b = [20.5 11 70 43.5];
labels = {'Fixed 16','Fixed 32','Fixed 64','Fixed 128','Fixed 256','Sequential'};
a = rowsPanel(g,b,[0 100],0:20:100,[0.44 6.56],labels,1:6);
gridLines(a,'x',0:20:100,C,false);
colours = [C.blue;C.orange;C.pale];
for r = 1:6
    pct = 100*D.votes(r,2:4)/D.votes(r,5);
    breaks = [0 cumsum(pct)];
    breaks(end) = 100;   % eliminate floating-point noise at the outer edge
    for j = 1:3
        block(a,breaks(j:j+1),r+[-0.336 0.336],colours(j,:));
    end
    labelData(g,a,2.2,r,sprintf('%.1f%%',pct(1)),'left',C.tick,C.white,'bold');
end
xLabel(g,b,'Share of all inputs (%)');
% The three stack positions also encode the outcomes in grayscale.
keyX = [14 40 64];
keyLabels = {'Correct','Wrong','Abstain'};
for j = 1:3
    block(g.paper,keyX(j)+[0 4.1],[69.6 72.2],colours(j,:));
    writeAt(g,keyX(j)+5.6,70.9,keyLabels{j},'left',C.key,'normal',0);
end
b = [119 11 54 43.5];
labels = {'One draw','Deterministic','Sequential','Fixed 256'};
ticks = [0.2 0.5 1 2 5 10 20];
a = rowsPanel(g,b,[0.14 59],ticks,[0.5 4.5],labels,1:4);
set(a,'XScale','log','XMinorTick','off','XTick',ticks, ...
    'XTickLabel',{'0.2','0.5','1','2','5','10','20'});
gridLines(a,'x',ticks,C,false);
for r = 1:4
    v = D.energy(r,2);
    marks(a,v,r,C.blue,'o',5.3,true);
    labelData(g,a,v*1.21,r,sprintf('%.3f',v),'left',C.tick,C.ink,'bold');
end
xLabel(g,b,'Energy per input (mJ, log scale)');
writeAt(g,146,70.9,'Including abstentions','center',C.key,'normal',0);
end

%% Source tables
function D = archivedData()
% Archived, numeric plot inputs for the manuscript of 7 December 2026.
% Table IDs and source row order are documented for each figure.
% Statistics including bootstrap bounds are read from the saved analyses.
% No external files, model objects or random number generators are used.

% Fig. 1 | historical_sites.csv. 1 = SHD, 2 = SSC.
% Each difference is sampled minus deterministic accuracy, in pp.
% dataset, seed, kernel_pp, mixer_pp, both_pp
D.historical = [
    1  42  -17.314487632508836  -5.477031802120136  -27.561837455830386;
    1  123  -9.319787985865723  -1.2367491166077715  -18.462897526501763;
    1  999  -9.231448763250881  -2.517667844522964  -16.077738515901064;
    2  42  -26.25355706015111  -6.966931606319293  -40.467078795015205;
    2  123  -21.975272299087422  -10.308115003434404  -34.51084290059857;
    2  999  -18.933372583652243  -6.010205082916298  -30.418997154351878;
];

% Fig. 2 | intervention/seed_results.csv. 1 = Libras, 2 = words.
% Within a seed the arms are early8, base and late8, in that order.
% task, seed, extra_early_pp, extra_none_pp, extra_late_pp, acc_early_pct, acc_none_pct, acc_late_pct
D.intervention = [
    1  93001  5.364583333333334  8.020833333333334  -1.7708333333333335  56.666666666666664  58.333333333333336  58.333333333333336;
    1  93002  8.776041666666664  9.166666666666666  -6.354166666666666  51.66666666666667  51.66666666666667  48.333333333333336;
    1  93003  6.510416666666666  7.057291666666666  -4.895833333333334  46.666666666666664  51.66666666666667  40;
    1  93004  13.046875  7.317708333333333  -3.125  56.666666666666664  45  51.66666666666667;
    1  93005  4.244791666666667  0.49479166666666674  -4.947916666666666  48.333333333333336  53.333333333333336  46.666666666666664;
    1  93006  11.25  8.619791666666666  -7.317708333333333  51.66666666666667  56.666666666666664  56.666666666666664;
    1  93007  18.59375  10.989583333333334  -0.7291666666666667  51.66666666666667  53.333333333333336  38.333333333333336;
    1  93008  3.984375  1.7447916666666665  -3.0208333333333335  30  46.666666666666664  46.666666666666664;
    1  93009  1.1979166666666665  4.114583333333332  2.8645833333333335  45  43.333333333333336  35;
    1  93010  6.145833333333334  5.9375  -1.09375  40  46.666666666666664  46.666666666666664;
    2  93001  1.375  -0.6458333333333335  -9.484375  87.66666666666667  89.33333333333333  82;
    2  93002  2.223958333333333  -0.30729166666666674  -9.348958333333334  88  89.33333333333333  82.33333333333334;
    2  93003  0.4010416666666667  2.171875  -9.90625  84.66666666666667  89  81.66666666666667;
    2  93004  1.9479166666666665  0.8697916666666667  -7.71875  87.66666666666667  88  79.66666666666666;
    2  93005  3.916666666666667  2.2395833333333335  -5.682291666666667  87.66666666666667  92.33333333333333  80.66666666666666;
    2  93006  2.197916666666667  -0.36979166666666674  -6.755208333333334  86.33333333333333  87.33333333333333  85.66666666666667;
    2  93007  1.3854166666666665  0.4895833333333333  -7.161458333333334  84  89  74;
    2  93008  0.7760416666666667  2.697916666666667  -6.25  88.33333333333333  87.66666666666667  82.66666666666667;
    2  93009  1.5104166666666665  0.06770833333333336  -6.177083333333333  87.66666666666667  87.66666666666667  82;
    2  93010  0.671875  -1.3489583333333333  -8.71875  88.66666666666667  88.33333333333333  85;
];

% Fig. 3 | decision/{results, audio_results, control_results}.json.
% Tasks 1-3 = EMG, body activity, cochlear digits. Mean and paired 95% bounds in pp.
% task, sampled, lo_sampled, hi_sampled, deterministic, lo_det, hi_det, vs_early, lo_early, hi_early, vs_split, lo_split, hi_split
D.decision = [
    1  2.6700484931751136  1.188936985976547  4.168701333301096  0.36009944201553845  -1.1859356684131583  1.9445619307623419  2.3383787106581027  0.7048977802220634  4.105465612897153  1.5370330882310068  0.4914926138643577  2.705889150857597;
    2  0.7538963424138135  -0.8608793670844895  2.1847801703741334  0.36015865620784526  -1.4967384735943383  2.19059607027475  0.8472566555302908  -1.1145528165261847  2.7324173852522082  -0.3849978631452945  -1.5249769663469632  0.7184239804115572;
    3  3.28929505229284  2.3688200799477075  4.198836924275945  -0.8688656476267099  -1.8986323411102177  0.140788415124698  1.5838696701528558  0.5214058100362026  2.7225698285398217  0.40734362429605775  -0.3211185765285602  1.1144282984714398;
];

% Fig. 4 | reference_seeds.csv, penalty minus standard. Same task IDs as Fig. 3.
% task, seed, kernel_pp, mixer_pp
D.fixed = [
    1  0  -0.5520639020210893  3.7145529257074514;
    1  1  1.2161686780814875  4.679943199495966;
    1  2  2.296510644848979  4.1011518978517785;
    1  3  3.4783588457345616  7.626447305173315;
    1  4  3.2101566289217374  1.5274057147846207;
    1  5  -0.47641935441836836  1.2169248344765293;
    1  6  -1.3009368536798718  2.839866213657757;
    1  7  1.4858860865101207  2.1806095027961447;
    1  8  -1.9873000278824549  3.388101512553618;
    1  9  -0.4748343299007871  6.117034662917774;
    2  0  -2.2511041803526126  -1.3680645373777907;
    2  1  0.968428400676288  2.606368199630225;
    2  2  -0.15812571008514453  -0.4125317000116411;
    2  3  0.9382057702041919  2.651644812613881;
    2  4  1.9859154400489132  3.3921572569116734;
    2  5  -1.0147322562781511  -0.3555522565802818;
    2  6  1.0332778951167825  3.3961489882068605;
    2  7  3.108469143968321  2.609923194048605;
    2  8  1.3371937537037297  0.5979954136257106;
    2  9  -3.219975094835064  -1.5359074538755522;
    3  0  -4.0174979887369275  1.9792085679806917;
    3  1  -0.5424125100563089  4.140687851971023;
    3  2  -1.4072556315366143  5.302192276749793;
    3  3  -1.4921057924376555  3.9779012469831088;
    3  4  -1.300407280772319  3.789973853580051;
    3  5  -2.3160951327433708  4.3971238938053006;
    3  6  -2.9087892196299237  4.809432823813353;
    3  7  -4.207310941271103  2.994267900241354;
    3  8  -1.7812248592115907  4.468146621078034;
    3  9  -2.9735267497989  3.2865295655671787;
];

% Fig. 4 | reference_comparison.csv, 1 = kernel, 2 = mixer.
% Crossed bootstrap over seeds and people. Independent of the Fig. 3 intervals.
% task, site, mean_pp, lo_pp, hi_pp
D.fixedCI = [
    1  1  0.6895526416194323  -0.5771427803217093  2.052081432518955;
    1  2  3.739203776941489  2.0986943846215773  5.474987094953939;
    2  1  0.2727553162167272  -1.4861892336575282  1.582755989383831;
    2  2  1.1582181917191694  -0.32439121224416056  2.72552949321953;
    3  1  -2.294662610619469  -3.256951427996782  -1.3659556013676595;
    3  2  3.9145464601769913  3.044604472546259  4.768021231395815;
];

% Fig. 5 | contrasts.csv, clean only. Rows 1-6 = fixed pairs, 7 = selected.
% 1 P-SpikeSSM masks 02 13 01 03 12 23. 2 CRISP masks 01 23 02 03 12 13.
% family, row, mean_pp, lo_pp, hi_pp
D.audio = [
    1  1  -1.4719791666666673  -2.391877604166665  -0.7141640625000005;
    1  2  0.26999999999999935  -0.7498984375000015  1.3358359375000002;
    1  3  -0.16218750000000076  -1.1710494791666686  0.7430312499999985;
    1  4  -0.8789583333333318  -1.8977109374999994  -0.05322395833332979;
    1  5  -0.18770833333333242  -1.3238567708333333  0.9580364583333304;
    1  6  -0.7605208333333328  -1.9056276041666689  0.22689322916666685;
    1  7  -0.2888541666666671  -1.3924244791666691  0.6235494791666656;
    2  1  0.02312499999999984  -0.16999999999999968  0.22469010416666632;
    2  2  8.2503125  6.643388020833332  10.117921875;
    2  3  1.2094791666666664  0.7571848958333326  1.6542812499999981;
    2  4  0.9056249999999996  0.3198958333333325  1.5868802083333324;
    2  5  0.295  -0.14083333333333367  0.6915651041666665;
    2  6  -0.2497916666666665  -0.6890651041666668  0.14448437499999953;
    2  7  8.2503125  6.643388020833332  10.117921875;
];

% Fig. S4 | reversal/models.csv, full strength. Tasks 1 = sport, 2 = vowel.
% task, width, seed, predicted_pp, observed_pp, paired_mc_se
D.reversal = [
    1  32  61001  -0.05964449579999165  -0.255391081871345  0.036920530151847056;
    1  32  61002  -0.06131385314384524  -0.9886695906432749  0.03363023949813881;
    1  32  61003  -0.01215564847660039  0.28234649122807015  0.03859396588194119;
    1  32  61004  0.4899077408556448  0.007309941520467836  0.03962295281486596;
    1  32  61005  -0.35423005219882997  -0.8502375730994152  0.03629532220096576;
    1  32  61006  0.28475016107850704  0.6697733918128655  0.04234801232010666;
    1  32  61007  0.3551815699669969  0.23940058479532164  0.026411622422578003;
    1  32  61008  -0.2673666049086887  -0.2590460526315789  0.033478523766647124;
    1  32  61009  0.30553467077201246  -0.06578947368421052  0.026668289522013257;
    1  32  61010  -0.12433107474677141  0.7935855263157895  0.044104886899113134;
    1  64  61001  -0.26178623838513815  -0.5729166666666666  0.03808235742721986;
    1  64  61002  0.24707333516848184  0.47514619883040937  0.0347779029043125;
    1  64  61003  0.05743450284271502  -0.2101608187134503  0.03691842123416608;
    1  64  61004  0.3511252068573689  0.06350511695906433  0.02960411491399301;
    1  64  61005  0.04205650528107707  -0.2604166666666667  0.03352821672586819;
    1  64  61006  -0.08092964138575187  -1.1275584795321638  0.033160374009902925;
    1  64  61007  0.14793893435983607  -0.11467470760233918  0.034214259227042305;
    1  64  61008  -0.05666570773387876  0.20422149122807018  0.020772758480851895;
    1  64  61009  0.022140988278975038  0.2640716374269006  0.030558652907870857;
    1  64  61010  0.12087872422806012  -0.3271198830409357  0.03505044272686286;
    2  32  61001  -0.3991183038332131  0.30405405405405406  0.1048654342839914;
    2  32  61002  0.11994165122735029  0.7896959459459459  0.09485177690901253;
    2  32  61003  0.2615840771059631  1.1613175675675675  0.1253538141224939;
    2  32  61004  0.14275992926296802  -0.10557432432432433  0.09141108161629628;
    2  32  61005  0.16879391215891348  0.9712837837837838  0.0931974466927856;
    2  32  61006  0.0778218232913509  1.7694256756756757  0.11840472632924415;
    2  32  61007  0.15701965312152896  0.033783783783783786  0.08628969325549476;
    2  32  61008  0.20204351405579693  0.7474662162162162  0.13060041970531497;
    2  32  61009  0.04820695388952445  0.7347972972972973  0.10775709014079188;
    2  32  61010  0.4606343730754998  0.9290540540540541  0.10949265561631019;
    2  64  61001  0.12481730141839487  0.1097972972972973  0.08442593714837139;
    2  64  61002  0.10642390049794026  0.47719594594594594  0.08356826850148473;
    2  64  61003  0.14703313658155326  0.20270270270270271  0.07198152291247456;
    2  64  61004  0.07394199890346237  0.14358108108108109  0.08659750916093714;
    2  64  61005  -0.09210116913481109  0.2829391891891892  0.06267972972233046;
    2  64  61006  0.5656722318977139  0.4222972972972973  0.0814010827409964;
    2  64  61007  -0.09308662266052359  0.2660472972972973  0.08286071313491801;
    2  64  61008  -0.018943024435524647  0.2829391891891892  0.09017645624912127;
    2  64  61009  0.8121286890175339  0.5194256756756757  0.06897522522522523;
    2  64  61010  0.49108830102162027  0.4096283783783784  0.08743517818683795;
];

% Fig. S4 | reversal/strata.csv. Near boundary, higher late variance.
% Baseline 1 = correct, 2 = wrong.
% task, baseline, observed_pp, model_input_pairs
D.boundary = [
    1  1  2.6859451468189235  2452;
    1  2  -3.316532258064516  1705;
    2  1  7.128193430656935  411;
    2  2  -2.9017857142857144  105;
];

% Fig. S5 | incident/results.json. 1 = pen digits, 2 = Arabic digits. Net loss target.
% task, width, induced_hits, margin_hits, n
D.confirm = [
    1  32  20  20  20;
    1  64  20  20  20;
    2  32  19  20  20;
    2  64  20  20  20;
];

% Fig. S5 | incident/results.json. Pooled = 0. Induced errors minus margin.
% task, mean_pp, lo_pp, hi_pp
D.confirmCI = [
    0  -1.25  -3.75  0;
    1  0  0  0;
    2  -2.5  -7.5  0;
];

% Fig. S1 | architecture_summary.csv. Expected credit out of five.
% Rules: margin, depth, variance, logit MSE, unperturbed margin.
% rule, crisp_hits, pspike_hits, lif_hits, loss_pp, lo_pp, hi_pp
D.rank = [
    1  5  4  5  1.2304046807973756  1.06173511228867  1.4237162503154177;
    2  5  4  5  1.2774413323239968  1.171579295987888  1.439920830179157;
    3  5  3  5  1.4329027882916983  1.1431917108251324  1.7552990158970476;
    4  5  3  5  1.2777961771385313  1.171579295987888  1.4409853646227606;
    5  2.5  2.5  2.5  4.223914963411557  3.9155153923795103  4.5928747161241485;
];

% Fig. S2 | sites_by_seed.csv and rankings_by_seed.csv. N-CARS only.
% Families 1-3 = CRISP, P-SpikeSSM, reset LIF. Site index converted to 1 or 2.
% family, seed, site1_pp, site2_pp, predicted_higher_1based
D.prospective = [
    1  42  8.776495079485239  1.0373296744890235  1;
    1  123  12.34623391370174  2.2396621877365632  1;
    1  999  11.509982967448902  1.6464799394398182  1;
    1  2027  9.250804314912946  1.3714752081756245  1;
    1  31415  8.884131339894019  1.668362036336109  1;
    2  42  4.618896669190007  1.8357305071915215  1;
    2  123  1.2845382286146858  1.0095334973504921  1;
    2  999  2.4768168054504165  2.4714941332323996  2;
    2  2027  1.961700416351249  1.702072293716881  1;
    2  31415  0.5239875094625284  1.2348599545798638  2;
    3  42  9.28510598031794  0.5760314155942468  1;
    3  123  7.016464799394399  0.5665688872066617  1;
    3  999  10.858842732778198  0.6600113550340652  1;
    3  2027  8.016535768357304  0.48318035579106733  1;
    3  31415  10.745292392127176  0.6588285389856169  1;
];

% Fig. S3 | extension/group_results.csv, unconditional. Tasks 1 = HAR, 2 = gesture.
% In this panel only, families 1-3 = CRISP, reset LIF, P-SpikeSSM.
% task, family, margin_pct, depth_pct
D.transfer = [
    1  1  100  100;
    1  2  100  100;
    1  3  100  80;
    2  1  100  100;
    2  2  100  100;
    2  3  50  50;
];

% Fig. S3 | extension/group_results.csv. Task 0 = pooled. Margin minus depth.
% sites, task, diff_pp, lo_pp, hi_pp
D.transferCI = [
    2  0  3.3333333333333335  -5  10;
    2  1  6.666666666666667  0  16.666666666666664;
    2  2  0  -16.666666666666664  16.666666666666664;
    4  0  -10  -50  25;
    4  1  -30  -70  10;
    4  2  10  -30  50;
];

% Fig. S6 | vote_budgets.csv. Counts refer to the same set of 2264 SHD inputs.
% fixed_budget_or_0_for_sequential, correct, wrong_accept, abstain, n
D.votes = [
    16  1827  119  318  2264;
    32  1892  163  209  2264;
    64  1926  194  144  2264;
    128  1948  216  100  2264;
    256  1957  232  75  2264;
    0  1953  230  81  2264;
];

% Fig. S6 | power_trace_summary.json, incremental energy.
% 1 = single draw, 2 = deterministic, 3 = sequential, 4 = fixed 256.
% mode, energy_mJ_per_input
D.energy = [
    1  0.20873268574743714;
    2  0.563939422448099;
    3  2.6038006011917;
    4  18.745411327036532;
];

end
