function make_fig4()
% Largest verified training batch under a shared 74,155 MiB allocator budget.
% One memory-selected block per task, filter count and method. See fig4.csv.
folder=fileparts(mfilename('fullpath'));
a=readtable(fullfile(folder,'fig4.csv'),'TextType','string');
assert(height(a)==50 && all(a.seed==51001 & a.selection=="memory"));
assert(all(a.cap_MiB==74155 & a.status=="ok" & a.limit=="allocator_oom"));
assert(all(a.B<a.upper_B & (a.upper_B-a.B)./a.B<=.05));
assert(all(a.source=="original" | a.source=="recovery"));
K=[1 4 8 16 32];
methods=["bptt","remat","fft","one","two"];
tasks=["shd","activity"];
steps=[100 1600]; count=[7340 40];
titles={'SHD, 100 steps','MHEALTH, 1,600 steps'};
letters='ab';
values=zeros(5,5,2);
for p=1:2
    for i=1:5
        d=a(a.task==tasks(p) & a.K==K(i),:);
        assert(height(d)==5 && all(d.T==steps(p)) && numel(unique(d.weights_sha))==1);
        assert(all(d.repeated==max(0,d.B-count(p))));
        for j=1:5
            r=d(d.method==methods(j),:);
            assert(height(r)==1 && r.B>0);
            values(j,i,p)=r.B;
        end
    end
end
% The two schedules are plotted together only after the ten equalities pass.
assert(isequal(values(4,:,:),values(5,:,:)));
[f,ax,s]=canvas(92); done=onCleanup(@()close(f));
colors=[s.ink;s.red;s.blue;s.teal];
top=49;bottom=191;
styles={'-','--',':','-'};
markers={'s','v','d','o'};
labels={'Stored BPTT','Replay BPTT','FFT convolution','One and two scans'};
maximum=[32000 16000];
for p=1:2
    dx=(p-1)*254;
    l=dx+36;r=dx+243;
    x=linspace(l+9,r-9,5);
    y=@(v) bottom-(bottom-top)*v/maximum(p);
    txt(ax,dx+4,10,letters(p),12.5,s.ink,'left','bold');
    txt(ax,dx+19,10,titles{p},11.75,s.ink,'left');
    txt(ax,dx+4,28,'Largest verified batch (examples)',10.75,s.ink,'left');
    for tick=0:maximum(p)/4:maximum(p)
        if tick>0
            line(ax,[l r],y([tick tick]),'LineStyle',':','Color',s.ink,'LineWidth',.25);
            val=sprintf('%d,000',tick/1000);
        else
            val='0';
        end
        txt(ax,l-5,y(tick),val,10,s.ink,'right');
    end
    rule(ax,[l l r],[top-5 bottom bottom],s.ink,.58);
    for i=1:5
        rule(ax,[x(i) x(i)],bottom+[0 3],s.ink,.5);
        txt(ax,x(i),bottom+11,num2str(K(i)),10.5,s.ink);
    end
    txt(ax,(l+r)/2,bottom+27,'Filters per neuron (K)',10.75,s.ink);
    for j=1:4
        assert(all(values(j,:,p)<=maximum(p)));
        curve(ax,x,y(values(j,:,p)),styles{j},colors(j,:),j);
    end
    for j=1:4
        dots(ax,x,y(values(j,:,p)),markers{j},colors(j,:),s,j);
    end
end
rule(ax,[4 499],[231 231],s.ink,.42);
legendX=[10 125 241 368];
for j=1:4
    x=legendX(j);
    curve(ax,x+[0 26],[245 245],styles{j},colors(j,:),j);
    dots(ax,x+13,245,markers{j},colors(j,:),s,j);
    txt(ax,x+32,245,labels{j},10.75,s.ink,'left');
end
saveplot(f,folder,'fig4');
d=imfinfo(fullfile(folder,'fig4.png'));
assert(all(abs([d.Width d.Height]-[178 92]*600/25.4)<4));
fprintf('fig4 complete, %d by %d pixels\n',d.Width,d.Height);
end

function curve(ax,x,y,style,c,j)
width=[1.2 1.35 1.6 1.7];
line(ax,x,y,'LineStyle',style,'Color',c,'LineWidth',width(j));
end
function dots(ax,x,y,symbol,c,s,j)
% The smaller blue diamond sits inside the open square at MHEALTH K=8.
sizes=[7.5 5.3 5.5 5.4];
face=c;edge=s.white;w=.42;
if j==1, face=s.white;edge=c;w=1.05;end
line(ax,x,y,'LineStyle','none','Marker',symbol,'MarkerSize',sizes(j), ...
    'MarkerFaceColor',face,'MarkerEdgeColor',edge,'LineWidth',w);
end
function [f,ax,s]=canvas(heightmm)
% Geometry in physical points. A 178 mm page fits a full two-column slot.
s.w=178*72/25.4; s.h=heightmm*72/25.4;
s.ink=[0 0 0];s.white=[1 1 1];s.teal=[0 158 115]/255;
s.red=[213 94 0]/255;s.blue=[0 114 178]/255;s.sky=[86 180 233]/255;
s.orange=[230 159 0]/255;s.purple=[204 121 167]/255;
assert(any(strcmpi(listfonts,'Times New Roman')),'Times New Roman is required.');
f=figure('Visible','off','Color',s.white,'NumberTitle','off','Units','inches',...
    'Position',[1 1 s.w/72 s.h/72],'PaperUnits','inches','PaperSize',[s.w s.h]/72,...
    'PaperPositionMode','manual','PaperPosition',[0 0 s.w s.h]/72);
ax=axes(f,'Visible','off','NextPlot','add','Units','normalized','Position',[0 0 1 1],...
    'XLim',[0 s.w],'YLim',[0 s.h],'YDir','reverse','Color','none',...
    'FontName','Times New Roman','FontSize',10.5);
end
function txt(ax,x,y,t,sz,rgb,align,weight)
if nargin<7,align='center';end
if nargin<8,weight='normal';end
text(ax,x,y,char(t),'FontName','Times New Roman','FontUnits','points',...
    'FontSize',sz,'FontWeight',weight,'FontAngle','normal','Color',rgb,'Interpreter','none',...
    'Clipping','off','VerticalAlignment','middle','HorizontalAlignment',align);
end
function rule(ax,x,y,c,w)
line(ax,x,y,'Color',c,'LineWidth',w);
end
function saveplot(f,folder,name)
drawnow;
p=fullfile(folder,name);
savefig(f,[p '.fig']);
print(f,[p '.pdf'],'-dpdf','-vector');
print(f,[p '.png'],'-dpng','-r600');
end
