function make_fig1()
% Four gradient calculations and the extra live tensor allocation of stored BPTT.
% Run beside fig1.csv. One row per filter count and method from the D38 audit.
folder=fileparts(mfilename('fullpath')); stem='fig1';
[f,a,s,t]=sheet(folder,stem); cleaner=onCleanup(@()close(f));
assert(height(t)==10 && all(t.task=="shd" & t.B==128 & t.T==100 & ...
    t.C==t.T & t.H==256 & t.depth==4 & t.seed==51001));
assert(all(t.peak_MiB==t.eval_peak_MiB));
saved=sortrows(t(t.method=="bptt",:),'K');
one=sortrows(t(t.method=="one",:),'K');
k=saved.K;
assert(isequal(k,[1;4;8;16;32]) && isequal(one.K,k));
assert(all(saved.weights_sha==one.weights_sha & saved.batch_sha==one.batch_sha));
observed=saved.eval_peak_MiB-one.eval_peak_MiB;
% Each hidden state occupies four bytes in FP32. The readout is excluded.
slope=4*saved.B.*saved.T.*saved.H.*saved.depth/2^20;
predicted=slope.*k;
assert(all(slope==50) && isequal(observed-predicted,[1;0;0;0;0]));
% A four-step illustration. Filled squares denote the modal states saved
% from the initial forward calculation, not the working memory of a scan.
panel(a,s,3,11,'a','One block of four steps');
seg(a,[282 282],[3 260],s.rule,.4);
txt(a,3,34,'Method',10.5,s.black,'left');
txt(a,121,29,'Saved states',10.5,s.black);
txt(a,220,34,'Gradient calculation',10.5,s.black);
stepX=93+14*(0:4);
for j=1:5
    txt(a,stepX(j),43,num2str(j-1),10,s.black);
end
for y=[51 86 136 186 225]
    seg(a,[3 274],[y y],s.rule,.4);
end
rowY=[69 111 161 205];
cols=[s.black;s.red;s.blue;s.green];
for i=1:4
    y=rowY(i);c=cols(i,:);
    if i<3
        label={'Stored BPTT','Replay BPTT'};
        txt(a,3,y,label{i},10.5,s.black,'left');
    else
        label={'Two scans','One scan'};
        txt(a,3,y-7,'CLEAR',10.5,s.black,'left');
        txt(a,3,y+7,label{i-2},10.5,s.black,'left');
    end
    seg(a,stepX([1 end]),[y y],s.rule,.42);
    for j=1:5
        fill=s.white;edge=s.rule;
        if i==1 || j==1, fill=c;edge=c; end
        mark(a,stepX(j),y,'s',6.8,fill,edge,.9);
    end
end
scan(a,s,69,'Read states',s.black,-1);
scan(a,s,99,'Rebuild states',s.red,1);
scan(a,s,122,'Read states',s.red,-1);
scan(a,s,149,'Track sensitivities',s.blue,1);
scan(a,s,172,'Input gradient',s.blue,-1);
scan(a,s,205,'Carry Q, U and V',s.green,-1);
mark(a,8,237,'s',6.8,s.black,s.black,.9);
txt(a,18,237,'Saved',10.5,s.black,'left');
mark(a,63,237,'s',6.8,s.white,s.rule,.65);
txt(a,73,237,'Not saved',10.5,s.black,'left');
txt(a,145,237,'State 0 enters the block.',10.5,s.black,'left');
txt(a,3,254,'All four methods keep the input sequence.',10.5,s.black,'left');
% Both axes are linear. The measured peak includes all live tensors.
panel(a,s,291,11,'b','Peak memory on SHD');
txt(a,291,32,'Stored BPTT minus one scan (MiB)',10.25,s.black,'left');
left=323; right=447; bottom=184; top=47;
X=@(v) left+(right-left)*v/34;
Y=@(v) bottom-(bottom-top)*v/1700;
labels={'0','400','800','1,200','1,600'};
for j=1:5
    y=Y(400*(j-1));
    if j>1
        line(a,[left right],[y y],'LineStyle',':','Color',s.black,'LineWidth',.25);
    end
    txt(a,left-5,y,labels{j},10,s.black,'right');
end
seg(a,[left left right],[top bottom bottom],s.black,.58);
for j=1:numel(k)
    x=X(k(j));
    seg(a,[x x],bottom+[0 3],s.black,.5);
    txt(a,x,bottom+11,num2str(k(j)),10,s.black);
end
txt(a,(left+right)/2,211,'Filters per neuron (K)',10.5,s.black);
seg(a,X(k),Y(predicted),s.red,1.45);
mark(a,X(k),Y(observed),'o',6.8,s.blue,s.white,.65);
seg(a,[291 449],[222 222],s.rule,.38);
mark(a,303,234,'o',6.8,s.blue,s.white,.65);
txt(a,319,234,'Measured difference',10.5,s.black,'left');
seg(a,[293 313],[251 251],s.red,1.45);
txt(a,319,251,'State history (50K MiB)',10.5,s.black,'left');
emit(f,folder,stem);
end
function scan(a,s,y,note,c,direction)
txt(a,220,y-5,note,10.5,s.black);
l=170;r=270;
if direction<0, l=270;r=170; end
seg(a,[l r-3*direction],[y+4 y+4],c,1.45);
patch(a,r+[0 -6 -6]*direction,y+[4 1.1 6.9],c,'EdgeColor','none');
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
