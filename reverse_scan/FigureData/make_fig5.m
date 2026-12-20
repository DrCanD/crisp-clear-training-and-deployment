function make_fig5()
% Matched D39 training updates. Run beside the accompanying fig5.csv.
% Bar height and number are the median. Whiskers give the two quartiles.
folder=fileparts(mfilename('fullpath'));
a=readtable(fullfile(folder,'fig5.csv'),'TextType','string');
assert(height(a)==432 && all(a.K==8 & a.C==a.T & a.seed==51001 & a.ms>0));
method=["one","two","fft"]; mode=["eager","graph"]; task=["shd","activity"];
spec=[100 128 256 4;1600 8 64 2];
Q=zeros(2,2,3,3);
for p=1:2
    d=a(a.task==task(p),:);
    assert(height(d)==216 && all([d.T d.B d.H d.depth]==spec(p,:),'all'));
    assert(isequal(sort(6*d.group+d.slot),(0:215)'));
    for i=1:2
        for j=1:3
            z=sortrows(d(d.mode==mode(i) & d.method==method(j),:),'group');
            assert(isequal(z.group,(0:35)'));
            assert(all(sort(reshape(z.slot,6,6),1)==(0:5)','all'));
            % Type 7 sample quantiles. The audit interpolates (n-1)*p.
            q=interp1(0:35,sort(z.ms),35*[.25 .5 .75],'linear');
            assert(max(abs([z.q1_ms z.median_ms z.q3_ms]-q),[],'all')<1e-9);
            Q(p,i,j,:)=q;
        end
    end
end

[f,ax,s]=canvas(); done=onCleanup(@()close(f));
colors=[s.teal;s.blue;s.orange];
letters='ab'; titles={'SHD, 100 steps','MHEALTH, 1,600 steps'};
ticksets={0:3:15,0:2:10};
top=34; base=161;
for p=1:2
    dx=(p-1)*255;
    left=dx+23; right=dx+244;
    t=ticksets{p};
    y=@(v)base-(base-top)*v/t(end);
    txt(ax,dx+4,10,letters(p),12.5,'left','bold');
    txt(ax,dx+19,10,titles{p},11.75,'left');
    txt(ax,right,10,'Median update time (ms)',10.25,'right');
    rule(ax,[dx+4 right],[21 21],.42);
    for tick=t
        if tick>0
            line(ax,[left right],y([tick tick]),'Color','k','LineWidth',.24,'LineStyle',':');
        end
        rule(ax,[left-2.5 left],y([tick tick]),.5);
        txt(ax,left-6,y(tick),num2str(tick),10,'right');
    end
    for i=1:2
        center=left+54+(i-1)*113;
        if i==1, label='Eager'; else, label='CUDA graph'; end
        txt(ax,center,base+11,label,10.75);
        for j=1:3
            q=reshape(Q(p,i,j,:),1,3);
            assert(q(3)<=t(end));
            x=center+32*(j-2);
            barbox(ax,x,y(q(2)),base,22,colors(j,:));
            interval(ax,x,y(q(1)),y(q(3)));
            number=txt(ax,x,y(q(3))-8.25,sprintf('%.3f',q(2)),9.9);
            set(number,'BackgroundColor','w','Margin',.2);
        end
    end
    rule(ax,[left left right],[top base base],.59);
end
% Within each mode, bar order also identifies the method in grayscale.
labels={'One scan','Two scans','FFT'}; lx=[66 145 229]; ly=194;
for j=1:3
    barbox(ax,lx(j),ly-4,ly+4,11,colors(j,:));
    txt(ax,lx(j)+10,ly,labels{j},10.5,'left');
end
interval(ax,291,ly-4.5,ly+4.5);
txt(ax,301,ly,'Q1 to Q3 over 36 updates',10.5,'left');
drawnow;
prefix=fullfile(folder,'fig5');
savefig(f,[prefix '.fig']);
print(f,[prefix '.pdf'],'-dpdf','-vector');
print(f,[prefix '.png'],'-dpng','-r600');
end

function [f,ax,s]=canvas()
w=178*72/25.4; h=73*72/25.4;
s.teal=[0 158 115]/255; s.blue=[0 114 178]/255; s.orange=[230 159 0]/255;
assert(any(strcmpi(listfonts,'Times New Roman')),'Times New Roman must be installed.');
f=figure('Visible','off','Color','w','NumberTitle','off','Units','inches',...
    'Position',[1 1 w/72 h/72],'PaperUnits','inches','PaperSize',[w h]/72,...
    'PaperPositionMode','manual','PaperPosition',[0 0 w h]/72);
ax=axes(f,'Visible','off','NextPlot','add','Units','normalized','Position',[0 0 1 1],...
    'XLim',[0 w],'YLim',[0 h],'YDir','reverse','Color','none',...
    'FontName','Times New Roman','FontSize',10);
end
function obj=txt(ax,x,y,t,sz,align,weight)
if nargin<6,align='center';end
if nargin<7,weight='normal';end
obj=text(ax,x,y,t,'FontName','Times New Roman','FontUnits','points',...
    'FontSize',sz,'FontWeight',weight,'FontAngle','normal','Color','k','Interpreter','none',...
    'Clipping','off','VerticalAlignment','middle','HorizontalAlignment',align);
end
function barbox(ax,x,y,base,w,c)
patch(ax,x+w*[-.5 .5 .5 -.5],[base base y y],c,'EdgeColor','none');
end
function interval(ax,x,lo,hi)
rule(ax,[x x],[lo hi],.63);
rule(ax,x+[-4 4],[lo lo],.54);
rule(ax,x+[-4 4],[hi hi],.54);
end
function rule(ax,x,y,w)
line(ax,x,y,'Color','k','LineWidth',w);
end

