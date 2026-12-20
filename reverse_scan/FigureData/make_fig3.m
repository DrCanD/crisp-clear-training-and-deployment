function make_fig3()
% D36, SHD. Run beside fig3.csv. Five seeds share the four filter counts.
% Each point is one run. A fixed horizontal offset separates neighboring dots.
folder=fileparts(mfilename('fullpath'));
a=readtable(fullfile(folder,'fig3.csv'),'TextType','string');
K=[1 2 4 8];v=zeros(5,4,2);
assert(height(a)==20 && all(a.strict_n==1840));
for i=1:4
    d=sortrows(a(a.K==K(i),:),'seed');
    assert(isequal(d.seed,(51001:51005)'));
    v(:,i,1)=100*d.strict_correct./d.strict_n;
    v(:,i,2)=1000*d.total_update_s/(24*58);
    assert(max(abs(v(:,i,1)-d.strict_pct))<1e-9);
    assert(max(abs(v(:,i,2)-d.update_ms))<1e-9);
end
[f,ax,s]=canvas(74);done=onCleanup(@()close(f));
letters='ab';
names={'Accuracy on unseen speakers (%)','Time per training update (ms)'};
summary={'Mean','Median'};
ticks={75:5:90,5:.1:5.4};
top=38;bottom=155;
for panel=1:2
    dx=(panel-1)*255;
    l=dx+29;r=dx+240;
    x=dx+[55 108 161 214];
    data=v(:,:,panel);
    txt(ax,dx+4,10,letters(panel),12.5,s.ink,'left','bold');
    txt(ax,dx+19,10,names{panel},11.75,s.ink,'left');
    if panel==1
        mid=mean(data); fmt='%.2f'; tfmt='%.0f';
    else
        mid=median(data); fmt='%.3f'; tfmt='%.1f';
    end
    t=ticks{panel};
    y=@(p)bottom-(p-t(1))*(bottom-top)/(t(end)-t(1));
    assert(all(data>=t(1) & data<=t(end),'all'));
    for tick=t
        if tick>t(1)
            line(ax,[l r],[y(tick) y(tick)],'LineStyle',':','Color',s.ink,'LineWidth',.25);
        end
        txt(ax,l-6,y(tick),sprintf(tfmt,tick),10,s.ink,'right');
    end
    rule(ax,[l l r],[top bottom bottom],s.ink,.58);
    % Aggregate and all five paired trajectories share the same vertical scale.
    offset=[-11 -6 0 6 11];
    for j=1:5
        rule(ax,x+offset(j),y(data(j,:)),s.sky,.65);
    end
    rule(ax,x,y(mid),s.ink,1.55);
    for j=1:5
        point(ax,x+offset(j),y(data(j,:)),s);
    end
    for j=1:4
        rule(ax,[x(j) x(j)],[bottom bottom+3],s.ink,.6);
        txt(ax,x(j),bottom+10,num2str(K(j)),10.5,s.ink);
    end
    txt(ax,mean(x),bottom+23,'Filters per hidden neuron',10.75,s.ink);
    rule(ax,[dx+4 r],[bottom+33 bottom+33],s.ink,.4);
    txt(ax,dx+4,bottom+44,summary{panel},10.5,s.ink,'left');
    for j=1:4
        txt(ax,x(j),bottom+44,sprintf(fmt,mid(j)),10.5,s.ink,'center','bold');
    end
    % Separate the symbol key from the scales to keep every run legible.
    rule(ax,dx+[30 46],[24 24],s.sky,.65);
    point(ax,dx+38,24,s);
    txt(ax,dx+51,24,'Individual runs',9.75,s.ink,'left');
    rule(ax,dx+[141 157],[24 24],s.ink,1.55);
    txt(ax,dx+162,24,summary{panel},9.75,s.ink,'left');
end
saveplot(f,folder,'fig3');
end
function point(ax,x,y,s)
line(ax,x,y,'LineStyle','none','Marker','o','MarkerSize',4.35,...
    'MarkerFaceColor',s.blue,'MarkerEdgeColor',s.white,'LineWidth',.42);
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
