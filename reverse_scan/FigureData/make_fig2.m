function make_fig2()
% Worked CRISP example with two real modes. See SOURCES12.md.
folder=fileparts(mfilename('fullpath')); stem='fig2';
[f,a,s,t]=sheet(folder,stem); cleaner=onCleanup(@()close(f));
assert(isequal(t.step,(1:12)') && isequal(find(t.input),[2;7;8]));
retain=[t.short_retention t.long_retention];
lambda=-log(retain);
d=-expm1(-lambda)./lambda;
h=zeros(13,2);
for k=1:12
    h(k+1,:)=retain(k,:).*h(k,:)+d(k,:)*t.input(k);
end
h=h(2:end,:);
mixed=sum(h.*[t.short_weight t.long_weight],2);
p=1./(1+exp(-t.slope.*(mixed-t.threshold)));
assert(max(abs([h mixed p]-[t.short_state t.long_state t.mixed t.probability]),[],'all')<1e-13);
assert(all(abs(h(3,:)./h(2,:)-[.25 .8])<1e-13));
% Shared time coordinates. Dashed boxes identify the two steps on the right.
x=27+(0:11)*23.65;
ix=[x(2)-9 x(3)+9]; xf=[x(1) x(end)];
for yy=[18 85 174;54 145 226]
    line(a,ix([1 2 2 1 1]),yy([1 1 2 2 1]),'Color',s.black,'LineStyle','--','LineWidth',.45);
end
for y=[61 152]
    seg(a,[3 450],[y y],s.rule,.4);
end
seg(a,[302 302],[4 260],s.rule,.4);
panel(a,s,3,10,'a','Projected input');
panel(a,s,3,73,'b','Filter states');
panel(a,s,3,163,'c','Output probability');
% Input contains one isolated unit pulse and a pair of successive unit pulses.
seg(a,xf,[51 51],s.black,.55);
for k=find(t.input)'
    seg(a,[x(k) x(k)],[51 22],s.black,1.45);
    mark(a,x(k),22,'o',5.5,s.black,s.black,.5);
end
txt(a,18,22,'1',10,s.black,'right');txt(a,18,51,'0',10,s.black,'right');
% Retention labels are distinct from the input coefficients d.
for k=1:2
    c=s.blue; face=s.white; sym='s'; name='Short';
    if k==2, c=s.green;face=c;sym='o';name='Long'; end
    xx=110+95*(k-1);
    seg(a,xx+[0 15],[73 73],c,1.2);
    mark(a,xx+7.5,73,sym,4.6,face,c,1);
    txt(a,xx+20,73,sprintf('%s (%.0f%%)',name,100*retain(1,k)),10.5,s.black,'left');
end
for v=0:2
    y=142-v*27;
    line(a,xf,[y y],'Color',s.black,'LineStyle',':','LineWidth',.25);
    txt(a,18,y,num2str(v),10,s.black,'right');
end
stateY=142-27*h;
seg(a,x,stateY(:,1),s.blue,1.45);
mark(a,x,stateY(:,1),'s',4.7,s.white,s.blue,1);
seg(a,x,stateY(:,2),s.green,1.45);
mark(a,x,stateY(:,2),'o',4.9,s.green,s.green,.5);
% Probability is the continuous output of this calculation.
for v=[0 .5 1]
    y=223-v*46;
    line(a,xf,[y y],'Color',s.black,'LineStyle',':','LineWidth',.25);
    txt(a,18,y,sprintf('%g',v),10,s.black,'right');
end
yp=223-46*p;
seg(a,x,yp,s.black,1.25);
mark(a,x,yp,'o',4.6,s.white,s.black,1);
for k=1:12
    txt(a,x(k),236,num2str(k),10,s.black);
end
txt(a,mean(xf),253,'Time step',10.5,s.black);
% Magnified numerical trace. All values are evaluated from the same recurrence.
detailX=[379 430];
for j=1:2
    txt(a,detailX(j),10,sprintf('Step %d',j+1),10.5,s.black,'center','bold');
end
names={'Input','Short','Long','Probability'};
yy=[36 99 128 188]; v=[t.input h p];
for j=1:4
    txt(a,309,yy(j),names{j},10.5,s.black,'left');
    fmt='%.3f';if j==1, fmt='%d';end
    for k=1:2
        txt(a,detailX(k),yy(j),sprintf(fmt,v(k+1,j)),10.5,s.black);
    end
end
seg(a,[309 448],[211 211],s.rule,.4);
txt(a,379,226,'When the input stops,',10.5,s.black);
txt(a,379,240,'the two states decay',10.5,s.black);
txt(a,379,254,'at different rates.',10.5,s.black);
emit(f,folder,stem);
end

function [f,a,s,t]=sheet(folder,stem)
% Okabe-Ito on white. Only solid data and black guides.
assert(any(strcmpi(listfonts,'Times New Roman')),'Times New Roman is required.');
s.black=[0 0 0]; s.blue=[0 114 178]/255; s.green=[0 158 115]/255;
s.red=[213 94 0]/255; s.sky=[86 180 233]/255;
s.rule=s.black; s.white=[1 1 1];
t=readtable(fullfile(folder,[stem '.csv']),'TextType','string');
dims=[16 9.3];
f=figure('Visible','off','Color','white','Name',stem,'NumberTitle','off', ...
    'Units','centimeters','Position',[2 2 dims],'PaperUnits','centimeters', ...
    'PaperPositionMode','manual','PaperSize',dims,'PaperPosition',[0 0 dims]);
a=axes(f,'FontName','Times New Roman','Units','normalized','Position',[0 0 1 1], ...
    'XLim',[0 dims(1)*72/2.54],'YLim',[0 dims(2)*72/2.54], ...
    'YDir','reverse','Visible','off','NextPlot','add','Color','none');
end
function panel(a,s,x,y,p,t)
txt(a,x,y,p,12.5,s.black,'left','bold');
txt(a,x+15,y,t,11,s.black,'left');
end
function txt(a,x,y,str,pt,c,align,weight)
if nargin<7, align='center'; end
if nargin<8, weight='normal'; end
text(a,x,y,char(str),'FontName','Times New Roman','FontUnits','points','FontSize',pt,...
    'Color',c,'HorizontalAlignment',align,'VerticalAlignment','middle', ...
    'FontWeight',weight,'Interpreter','none','Clipping','off');
end
function seg(a,x,y,c,w)
line(a,x,y,'Color',c,'LineWidth',w);
end
function mark(a,x,y,symbol,r,face,edge,w)
line(a,x,y,'LineStyle','none','Marker',symbol,'MarkerSize',r, ...
    'MarkerFaceColor',face,'MarkerEdgeColor',edge,'LineWidth',w);
end
function emit(f,folder,stem)
drawnow;
name=fullfile(folder,stem);
savefig(f,[name '.fig']);
print(f,[name '.pdf'],'-dpdf','-vector');
print(f,[name '.png'],'-dpng','-r600');
d=imfinfo([name '.png']);
assert(all(abs([d.Width d.Height]-[16 9.3]*600/2.54)<4));
fprintf('%s complete, %d by %d pixels\n',stem,d.Width,d.Height);
end
