in this froder,i improve the code,and the ort only be started one time!!so it can solve the problem of length_error.
and i found that if you want to move the code from Windows to this,you NEED:
1,change the path of the lib of OnnxRunTime,cause it have different forder struction.
2,change the in the OnnxRunTime.hpp and .cpp,the path need to change -> std::wstsr to std::string