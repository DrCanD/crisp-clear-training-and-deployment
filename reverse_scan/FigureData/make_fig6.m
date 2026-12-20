function make_fig6()
% Paired training time savings, from the 40 original matched runs.
% Positive percentages mean less time with one reverse scan.
folder=fileparts(mfilename('fullpath'));
a=readtable(fullfile(folder,'fig6.csv'),'TextType','string');
device=["RTX 4070" "RTX 4070" "RTX 4070" "TPU" "TPU" "TPU" "L4" "L4"];
task=["SHD" "SSC" "DVS Gesture" "SHD" "SSC" "DVS Gesture" "SHD" "SSC"];
target=[85 50 60 85 50 60 85 50];
V=zeros(8,5,2);
assert(height(a)==40);
for j=1:8
    rec=sortrows(a(a.device==device(j) & a.task==task(j),:),'seed');
    assert(isequal(rec.seed,(51001:51005)') && all(rec.target_pct==target(j)));
    if j<7, assert(all(rec.clock=="update")); else, assert(all(rec.clock=="wall")); end
    V(j,:,1)=100*(1-rec.one_s./rec.recomputed_s)';
    V(j,:,2)=100*(1-rec.one_s./rec.two_s)';
end
[f,ax,s]=canvas(); done=onCleanup(@()close(f));
txt(ax,4,10.5,'Device',10.5,'left');
txt(ax,62,10.5,'Task',10.5,'left');
txt(ax,132,10.5,'Target',10.5);
txt(ax,157,10.5,'a',12.25,'left','bold');
txt(ax,170,10.5,'Time saved vs replay (%)',10.3,'left');
txt(ax,334,10.5,'b',12.25,'left','bold');
txt(ax,348,10.5,'Time saved vs two scans (%)',10.3,'left');
rows=[32 51 70 92 111 130 152 171];
for y=[21 81 141 182]
    rule(ax,[4 501],[y y],.4);
end
for j=1:8
    txt(ax,62,rows(j),task(j),10,'left');
    txt(ax,132,rows(j),sprintf('%d%%',target(j)),10);
end
devices={'RTX 4070','TPU v5 lite','L4'}; labels={'Updates','Updates','Elapsed'};
mid=[51 111 161.5];
for g=1:3
    txt(ax,4,mid(g)-5.75,devices{g},10,'left');
    txt(ax,4,mid(g)+5.75,labels{g},9.5,'left');
end
% The two axes use equal point spacing and different origins.
left=[157 334]; minimum=[-4 -27]; width=128;
ticks={[0 10 20 30],[-25 -15 -5 0 5]};
for k=1:2
    x=@(p)left(k)+width*(p-minimum(k))/36;
    for t=ticks{k}
        guide(ax,x(t),t==0);
        rule(ax,[x(t) x(t)],[182 184.5],.38);
        txt(ax,x(t),191,num2str(t),9.5);
    end
    for j=1:8
        z=V(j,:,k);
        assert(all(z>=minimum(k) & z<=minimum(k)+36));
        for i=1:5
            yy=rows(j)+(i-3)*3.32;
            if z(i)>=0
                dot(ax,x(z(i)),yy,'o',s.teal,2.95);
            else
                dot(ax,x(z(i)),yy,'s',s.red,2.75);
            end
        end
        txt(ax,left(k)+width+35,rows(j),sprintf('%.2f',median(z)),10.25,'right');
    end
    txt(ax,left(k)+width+20,191,'Median',9.75);
end
dot(ax,77,208.5,'o',s.teal,5.2);
txt(ax,84.5,208.5,'One scan took less time',10.25,'left');
dot(ax,209,208.5,'s',s.red,4.8);
txt(ax,216,208.5,'One scan took more time',10.25,'left');
txt(ax,348,208.5,'Five paired runs per row',10.25,'left');
saveplot(f,folder,'fig6');
end

function [f,ax,s]=canvas()
% Layout in typographic points, with black axes and Okabe-Ito data colors.
s.w=178*72/25.4; s.h=78*72/25.4;
s.ink=[0 0 0]; s.teal=[0 158 115]/255; s.red=[213 94 0]/255; s.blue=[0 114 178]/255;
assert(any(strcmpi(listfonts,'Times New Roman')),'Times New Roman must be installed.');
f=figure('Visible','off','Color','w','NumberTitle','off','Units','inches',...
    'Position',[1 1 s.w/72 s.h/72],'PaperUnits','inches','PaperSize',[s.w s.h]/72,...
    'PaperPositionMode','manual','PaperPosition',[0 0 s.w s.h]/72);
ax=axes(f,'Visible','off','NextPlot','add','Units','normalized','Position',[0 0 1 1],...
    'XLim',[0 s.w],'YLim',[0 s.h],'YDir','reverse','Color','none',...
    'FontName','Times New Roman','FontSize',10);
end
function txt(ax,x,y,t,sz,align,weight)
if nargin<6, align='center'; end
if nargin<7, weight='normal'; end
text(ax,x,y,strrep(char(t),'-',char(8722)),'FontName','Times New Roman','FontUnits','points',...
    'FontSize',sz,'FontWeight',weight,'FontAngle','normal','Color','k','Interpreter','none',...
    'Clipping','off','VerticalAlignment','middle','HorizontalAlignment',align);
end
function rule(ax,x,y,w)
line(ax,x,y,'Color','k','LineWidth',w);
end
function guide(ax,x,main)
if main
    rule(ax,[x x],[21 182],.62);
else
    yy=24:5:180;
    ys=reshape([yy; yy+.7; nan(size(yy))],1,[]);
    rule(ax,repmat(x,size(ys)),ys,.23);
end
end
function dot(ax,x,y,marker,c,sizept)
line(ax,x,y,'LineStyle','none','Marker',marker,'MarkerSize',sizept,...
    'MarkerFaceColor',c,'MarkerEdgeColor','none');
end
function saveplot(f,folder,name)
drawnow;
p=fullfile(folder,name);
savefig(f,[p '.fig']);
print(f,[p '.pdf'],'-dpdf','-vector');
print(f,[p '.png'],'-dpng','-r600');
end
